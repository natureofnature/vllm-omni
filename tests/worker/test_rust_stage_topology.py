# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Exercise stage projection through real pipeline resolution, startup and RPC verification."""

from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
import torch

from tests.worker.test_rust_full import _exercise_three_stages, _output, _plane, _request, _until
from tests.worker.test_rust_qwen3_policy import _model
from vllm_omni.config import stage_config as cfg
from vllm_omni.config.model import OmniModelConfig
from vllm_omni.config.omni_config import VllmOmniConfig
from vllm_omni.config.pipeline_registry import resolve_pipeline_config
from vllm_omni.core.sched.omni_scheduling_coordinator import uses_native_resumable_speech
from vllm_omni.core.sched.output import OmniChunkRecvHandle
from vllm_omni.distributed.omni_connectors.utils.initialization import load_omni_transfer_config
from vllm_omni.distributed.omni_connectors.utils.topology import TOPOLOGY, attach_worker_graph, physical_edges
from vllm_omni.engine import stage_init_utils as init
from vllm_omni.engine.arg_utils import OmniEngineArgs
from vllm_omni.model_executor.models.qwen3_omni.pipeline import QWEN3_OMNI_PIPELINE
from vllm_omni.worker.rust_full import _stage_route, verify_rust_full_stages

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
DEPLOY = Path(cfg.__file__).resolve().parents[1] / "deploy"


@pytest.fixture
def native(monkeypatch):
    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", "rust_full")
    return pytest.importorskip("_omni_shm")


def _stages(key, streaming=None, file=None):
    profile = QWEN3_OMNI_PIPELINE if key == "qwen3_omni_moe" else resolve_pipeline_config(key)
    deploy = DEPLOY / (file or profile.default_deploy_config_name)
    overrides = {"skip_tokenizer_init": True}
    if streaming is not None:
        overrides["async_chunk"] = streaming
    config = VllmOmniConfig.from_pipeline_config(
        profile, cli_overrides=overrides, user_deploy_config=cfg.load_deploy_config(deploy)
    )
    stages = [config.stage_by_id(s.stage_id) for s in profile.stages]
    transfer = init.load_omni_transfer_config_for_model(key, str(deploy), local_stages=stages)
    return stages, transfer


def _project(stages, transfer):
    result = []
    for stage in stages:
        # The per-stage resolved mode wins over a global async_chunk flag.
        spec = init.get_stage_connector_spec(
            transfer, stage.stage_id, not stage.connector_config.async_chunk, stage_config=stage, local_stages=stages
        )
        config = {
            "name": spec.get("name", "SharedMemoryConnector"),
            "extra": dict(spec["extra"], stage_id=stage.stage_id),
        }
        attach_worker_graph(spec, config)
        options = dict(vars(stage.model_config))
        for key in (
            "use_v2_model_runner",
            "has_downstream_stages",
            "requires_full_payload_input",
            "supports_native_mrv2_data_plane",
            "supports_resumable_speech",
            "supports_pending_generation",
            "session_mode",
        ):
            options[key] = getattr(stage.model_config, key)
        for key in ("stage_id", "model_stage", "worker_type", "custom_process_next_stage_input_func", "input_sources"):
            options[key] = getattr(stage, key)
        options["stage_connector_config"] = config
        options["async_chunk"] = stage.connector_config.async_chunk
        if stage.model_stage == "thinker":
            options["hf_config"] = _model().hf_config
        result.append(
            SimpleNamespace(
                model_config=SimpleNamespace(**options),
                scheduler_config=SimpleNamespace(max_num_seqs=4),
                parallel_config=SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=1),
            )
        )
    return result


def _open(stages, configs, stack):
    planes, pools = [], []
    for stage, config in zip(stages, configs, strict=True):
        plane = _plane(config, stack)
        plane.set_omni_connector_output_sink(lambda _: None)
        planes.append(plane)
        pools.append(
            SimpleNamespace(
                stage_type="llm",
                stage_client=init.extract_stage_metadata_from_omni_stage_config(stage),
                stage_vllm_config=config,
                live_replica_ids=lambda: [0],
                collective_rpc=AsyncMock(return_value=[plane.coverage()]),
            )
        )
    return planes, pools


@pytest.mark.parametrize("streaming", [False, True])
def test_graph_survives_engine_args_and_real_omni_model_config(native, tmp_path, monkeypatch, streaming):
    from transformers import HiggsAudioV2Config

    hf = HiggsAudioV2Config()
    hf.get_text_config().max_position_embeddings = 65536
    hf.architectures = ["HiggsAudioV2ForConditionalGeneration"]
    hf.save_pretrained(tmp_path)
    for mode, cls in (("ar", "AR"), ("generation", "Generation")):
        monkeypatch.setattr(
            init.current_omni_platform,
            f"get_omni_{mode}_worker_cls",
            lambda mode=mode, cls=cls: f"vllm_omni.worker.gpu_{mode}_worker.GPU{cls}Worker",
        )
    stages, transfer = _stages("higgs_audio_v2", streaming)
    assert physical_edges(stages).workers == (((0, 1, True),) if streaming else ())
    for stage in stages:
        spec = init.get_stage_connector_spec(
            transfer if streaming else None, stage.stage_id, not streaming, stage_config=stage, local_stages=stages
        )
        args = init.build_engine_args_dict_from_omni_stage_config(stage, str(tmp_path), stage_connector_spec=spec)
        model = OmniEngineArgs(**init.filter_dataclass_kwargs(OmniEngineArgs, args)).create_model_config()
        assert isinstance(model, OmniModelConfig)
        config = model.stage_connector_config
        assert config[TOPOLOGY] == spec[TOPOLOGY]
        assert TOPOLOGY not in config["extra"]
        assert ("name" in config) is streaming
        assert _stage_route(native, model).needs_transport is streaming


@pytest.mark.asyncio
@pytest.mark.parametrize("key, streaming", [("personaplex", False), ("personaplex", True), ("covo_audio", False)])
@pytest.mark.parametrize("atomic", [False, True])
async def test_real_shm_deploy_with_duplex_or_implicit_edge(native, key, streaming, atomic, monkeypatch):
    stages, transfer = _stages(key, streaming)
    assert physical_edges(stages).workers == ((0, 1, streaming),)
    assert list(transfer.connectors) == [("0", "1")]
    spec = transfer.connectors[("0", "1")]
    assert spec.name == "SharedMemoryConnector" and spec.extra["implementation"] == "rust"
    spec.extra["atomic_chunk_shm"] = atomic
    configs = _project(stages, transfer)
    for config in configs:
        model = config.model_config
        assert (model.session_mode == "duplex") is (key == "personaplex")
        assert not uses_native_resumable_speech(model)
        edge = model.stage_connector_config
        assert spec.extra["wakeup_scope"] == edge["extra"]["wakeup_scope"]
        assert spec.extra["wakeup_scope"] not in repr(edge[TOPOLOGY])

    def reject(*args, **kwargs):
        pytest.fail("legacy stage builder called")

    monkeypatch.setattr(stages[0].custom_process_next_stage_input_func, reject)
    with ExitStack() as stack:
        (sender, receiver), pools = _open(stages, configs, stack)
        await verify_rust_full_stages(pools)
        receiver.register_receivers([OmniChunkRecvHandle("r", "s")])
        sender.register_request(_request())
        output = _output(0)
        if key == "covo_audio":
            output.sampled_token_ids = [[]]
            output.inter_stage_outputs = output.pooler_output = None
        else:
            output.inter_stage_outputs[0]["codes.audio"] = torch.arange(8).reshape(1, 8)
        sender.reserve_output(output)
        sender.publish_output(output)
        sender.request_terminal({"r"})
        sender.drain_outputs()
        sent = sender.coverage()["endpoint"]["sent"]
        assert sent >= 1 and not sender.get_omni_connector_output().permanent_send_failures
        _until(lambda: receiver.coverage()["endpoint"]["received"] == sent)
        if not streaming:
            assert receiver.recv_full_payload_inputs(None)["r"]["meta"]["finished"]
        assert not receiver.get_omni_connector_output().permanent_recv_failures


def test_duplex_qwen_fresh_utterance_uses_the_declared_three_stage_path(native):
    stages, transfer = _stages("qwen3_omni_moe", file="qwen3_omni_duplex.yaml")
    configs = _project(stages, transfer)
    assert physical_edges(stages).workers == ((0, 1, True), (1, 2, True))
    for config in configs:
        assert config.model_config.session_mode == "duplex" and not uses_native_resumable_speech(config.model_config)
    reports = _exercise_three_stages(configs, True)
    assert [r["topology"]["role"] for r in reports] == ["sender", "receiver", "receiver"]


@pytest.mark.parametrize(
    "index,field,value",
    [
        (0, "processor", None),
        (0, "processor", "plugin.unsupported"),
        (0, "processor", ""),
        (1, "sources", [True]),
        (1, "sources", [False]),
        (1, "sources", []),
        (1, "sources", [0, 0]),
        (1, "stage", True),
        (1, "full", False),
        (1, "async_chunk", True),
        (1, "worker_type", "ar"),
        (0, "session", "duplex"),
        (0, "credentials", "unexpected"),
    ],
)
def test_only_a_complete_exact_route_can_authorize_an_implicit_edge(native, index, field, value):
    stages, transfer = _stages("covo_audio", False)
    graph = _project(stages, transfer)[0].model_config.stage_connector_config[TOPOLOGY]
    graph[index][field] = value
    with pytest.raises((ValueError, TypeError)):
        native.StageRoute.physical_edges(graph)


@pytest.mark.parametrize("where", ["named", "inline", "stage", "hook", "options", "other_end"])
def test_graph_identity_is_reserved_before_and_after_spec_hooks(native, monkeypatch, where):
    injected: dict[str, Any] = {TOPOLOGY: []}
    stages, transfer = _stages("covo_audio", False)
    with pytest.raises(ValueError, match="topology"):
        if where in ("named", "inline", "stage", "options"):
            data: dict[str, Any] = {
                "name": "SharedMemoryConnector",
                **({"extra": injected} if where == "options" else injected),
            }
            named = {"connector": data} if where == "named" else {}
            stage: dict[str, Any] = {
                "stage_id": 0,
                **(
                    injected
                    if where == "stage"
                    else {"output_connectors": {"to_stage_1": "connector" if named else data}}
                ),
            }
            load_omni_transfer_config(config_dict={"connectors": named, "stages": [stage]})
        else:
            if where == "hook":
                monkeypatch.setattr(init, "_resolve_omni_metadata_hook", lambda _: lambda *_: injected)
            else:
                transfer.connectors[("0", "1")].extra.update(injected)
            _project(stages, transfer)


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_legacy_deploy_and_empty_spec_unchanged(native, monkeypatch, backend):
    stages, _ = _stages("covo_audio", False)
    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", backend)
    path = str(DEPLOY / "covo_audio.yaml")
    transfer = init.load_omni_transfer_config_for_model("covo_audio", path, local_stages=stages)
    assert not transfer.connectors
    for stage in stages:
        assert not init.get_stage_connector_spec(
            transfer, stage.stage_id, False, stage_config=stage, local_stages=stages
        )


def test_no_implicit_edges_on_remote_or_unresolved_launch(native):
    stages, _ = _stages("personaplex", False)
    remote = init.load_omni_transfer_config_for_model(
        "covo_audio", str(DEPLOY / "covo_audio.yaml"), deployment_scope="remote"
    )
    assert not remote.connectors
    with pytest.raises(ValueError, match="resolved local peers"):
        init.get_stage_connector_spec(remote, 0, False, stage_config=stages[0])
    with pytest.raises(ValueError, match="--deploy-config"):
        init.load_omni_transfer_config_for_model("step_audio_2", None, local_stages=stages)


def test_explicit_provider_overrides_implicit_edge_without_projecting_its_extras(native):
    stages, _ = _stages("covo_audio", False)
    spec: dict[str, Any] = {"name": "MooncakeStoreConnector", "extra": {"local_hostname": "private-host"}}
    raw = {"stages": [{"stage_id": 0, "output_connectors": {"to_stage_1": spec}}]}
    edges = physical_edges(stages)
    transfer = load_omni_transfer_config(config_dict=raw, native_edges=edges, deployment_scope="deployment")
    assert transfer.connectors[("0", "1")].name == spec["name"]
    for config in _project(stages, transfer):
        connector = config.model_config.stage_connector_config
        assert connector["extra"]["wakeup_scope"] == "deployment"
        assert "private-host" not in repr(connector[TOPOLOGY])
    spec["extra"]["implementation"] = "python"
    with pytest.raises(ValueError, match="rust_full|implementation"):
        load_omni_transfer_config(config_dict=raw, native_edges=edges)


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["missing", "role", "peer", "mode", "source", "engine"])
async def test_worker_report_must_agree_with_independent_engine_bindings(native, change):
    stages, transfer = _stages("covo_audio", False)
    configs = _project(stages, transfer)
    with ExitStack() as stack:
        _, pools = _open(stages, configs, stack)
        await verify_rust_full_stages(pools)
        report = deepcopy(pools[0].collective_rpc.return_value[0])
        topology = report["topology"]
        if change == "missing":
            del report["topology"]
        elif change == "role":
            topology["role"] = "receiver"
        elif change == "peer":
            topology["outgoing"]["target"] = True
        elif change == "mode":
            topology["outgoing"]["target_streaming"] = True
        elif change == "engine":
            pools[1].stage_client.engine_input_source = []
        else:
            configs[0].model_config.stage_connector_config[TOPOLOGY][1]["sources"] = []
        pools[0].collective_rpc.return_value = [report]
        with pytest.raises((RuntimeError, ValueError), match="rust_full"):
            await verify_rust_full_stages(pools)


@pytest.mark.parametrize(
    "backend, local", [("rust_full", True), ("rust_full", False), ("python", True), ("rust", True)]
)
def test_runtime_resolves_implicit_shm_only_for_complete_local_graph(native, monkeypatch, backend, local):
    from vllm_omni.engine import stage_runtime

    stages, _ = _stages("covo_audio", False)
    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", backend)
    monkeypatch.setattr(stage_runtime, "compute_replica_layout", lambda *a, **kw: ([1, 1], {}))
    monkeypatch.setattr(stage_runtime, "prepare_engine_environment", lambda: None)
    cls = stage_runtime.StageRuntime if local else stage_runtime.DistStageRuntime
    runtime: Any = object.__new__(cls)
    runtime._stage_configs = stages
    runtime._model = "covo_audio"
    runtime._config_path = str(DEPLOY / "covo_audio.yaml")
    runtime._deployment_id = "session"
    monkeypatch.setattr(runtime, "_get_local_replica_counts", lambda: None)
    monkeypatch.setattr(runtime, "_build_logical_stage_init_plans", lambda transfer, *_: transfer)
    for method in ("_validate_mps_topology", "_validate_native_kv_topology"):
        monkeypatch.setattr(runtime, method, lambda plans: None)
    transfer: Any = stage_runtime.StageRuntime._prepare_stage_plans(runtime)
    if backend == "rust_full" and local:
        assert list(transfer.connectors) == [("0", "1")]
        assert transfer.connectors[("0", "1")].extra["wakeup_scope"] == "session"
    else:
        assert not transfer.connectors


@pytest.mark.asyncio
async def test_local_startup_cannot_silently_revert_to_an_unprojected_route(native):
    stages, transfer = _stages("covo_audio", False)
    configs = _project(stages, transfer)
    for config in configs:
        del config.model_config.stage_connector_config[TOPOLOGY]
    with ExitStack() as stack:
        _, pools = _open(stages, configs, stack)
        with pytest.raises(ValueError, match="complete projection"):
            await verify_rust_full_stages(pools, local_stages=stages)
        for pool in pools:
            pool.collective_rpc.assert_not_called()


def test_no_store_can_disappear_from_transport_free_full_higgs(native):
    stages, _ = _stages("higgs_audio_v2", False)
    raw = {"stages": [{"stage_id": 0, "output_connectors": {"to_stage_1": {"name": "MooncakeStoreConnector"}}}]}
    with pytest.raises(ValueError, match="transport-free"):
        load_omni_transfer_config(config_dict=raw, native_edges=physical_edges(stages))
    transfer = load_omni_transfer_config(config_dict=raw)
    with pytest.raises(ValueError, match="transport-free"):
        _project(stages, transfer)


@pytest.mark.parametrize("local", [False, True])
def test_real_logical_stage_planner_passes_resolved_peers_only_for_local(native, monkeypatch, local):
    from vllm_omni.engine import stage_runtime

    stages, transfer = _stages("personaplex", True)
    cls = stage_runtime.StageRuntime if local else stage_runtime.DistStageRuntime
    runtime: Any = object.__new__(cls)
    runtime._stage_configs = stages
    runtime._async_chunk = True
    monkeypatch.setattr(runtime, "_get_local_replica_counts", lambda: None)

    class ProjectedError(Exception):
        pass

    def stop_before_model_load(**kwargs):
        assert kwargs["local_stages"] == (stages if local else ())
        spec = init.get_stage_connector_spec(**kwargs)
        assert spec[TOPOLOGY][0]["session"] == "duplex"
        raise ProjectedError

    monkeypatch.setattr(stage_runtime, "get_stage_connector_spec", stop_before_model_load)
    with pytest.raises(ProjectedError if local else ValueError, match=None if local else "resolved local peers"):
        runtime._build_logical_stage_init_plans(transfer, [1, 1], {})


@pytest.mark.parametrize("key", ["personaplex", "qwen3_omni_moe"])
@pytest.mark.parametrize("atomic", [False, True])
def test_duplex_abort_reuses_local_id_and_fences_old_decode(native, key, atomic, monkeypatch):
    import threading

    stages, transfer = _stages(key, True, "qwen3_omni_duplex.yaml" if key == "qwen3_omni_moe" else None)
    for edge in transfer.connectors.values():
        edge.extra["atomic_chunk_shm"] = atomic
    configs = _project(stages, transfer)
    with ExitStack() as stack:
        tx, rx = (_plane(config, stack) for config in configs[-2:])
        source = tx.report()[0]
        entered, resume = threading.Event(), threading.Event()
        original = torch.empty

        def block(*args, **kwargs):
            if threading.current_thread().name == f"omni-rust-full-recv-{source + 1}" and not entered.is_set():
                entered.set()
                assert resume.wait(5)
            return original(*args, **kwargs)

        monkeypatch.setattr(torch, "empty", block)

        def publish(stream, code):
            epoch = tx._endpoint.activate("r", stream)
            data = native.encode_payload(
                {"codes": {"audio": torch.tensor([code])}, "meta": {"finished": stream == "next"}}
            )
            assert tx._endpoint.deliver([("r", epoch, f"{stream}_{source}_0", data, None)]) == [("delivered", None)]
            assert tx._endpoint.retire("r", epoch)

        rx.register_receivers([OmniChunkRecvHandle("r", "prev")])
        try:
            publish("prev", 33)
            assert entered.wait(5)
            rx.abort_requests({"r"})
            rx.register_receivers([OmniChunkRecvHandle("r", "next")])
            publish("next", 91)
        finally:
            resume.set()
        _until(lambda: rx.coverage()["endpoint"]["stale"] == 1)
        _until(lambda: rx.coverage()["endpoint"]["received"] == 1)
        assert rx.pop_local_stage_payload("r")["codes"]["audio"].tolist() == [91]
        assert not rx.get_omni_connector_output().permanent_recv_failures
        rx.abort_requests({"r"})
        _until(lambda: all(plane.coverage()["quiescent"] for plane in (tx, rx)))


def _shm(**options):
    return {"name": "SharedMemoryConnector", "extra": options}


@pytest.mark.parametrize("key", ["covo_audio", "personaplex", "qwen3_omni_moe"])
@pytest.mark.parametrize("other", [2, 99])
@pytest.mark.parametrize("reverse", [False, True])
def test_unexpected_shm_endpoint_cannot_supply_model_options(native, key, other, reverse):
    stages, transfer = _stages(key, key != "covo_audio", "qwen3_omni_duplex.yaml" if key == "qwen3_omni_moe" else None)
    edges = [(f"to_stage_{other}", _shm(codec_chunk_frames=67)), ("to_stage_1", _shm(codec_chunk_frames=3))]
    if reverse:
        edges.reverse()
    raw = {"stages": [{"stage_id": 0, "output_connectors": dict(edges)}]}
    with pytest.raises(ValueError, match="Unexpected rust_full connector edge"):
        load_omni_transfer_config(config_dict=raw, native_edges=physical_edges(stages))
    # A caller-created transfer is subject to the same check before selection.
    transfer.connectors[("0", str(other))] = deepcopy(transfer.connectors[("0", "1")])
    with pytest.raises(ValueError, match="Unexpected rust_full connector edge"):
        _project(stages, transfer)


@pytest.mark.parametrize("key", ["runtime", "sources", "unresolved", "missing"])
def test_unresolved_or_mismatched_edges_fail_before_admission(native, key):
    stages, transfer = _stages("covo_audio", False)
    if key == "missing":
        transfer.connectors.clear()
        with pytest.raises(ValueError, match="Missing rust_full physical"):
            _project(stages, transfer)
        return
    raw: dict[str, Any] = {"stages": [{"stage_id": 0}, {"stage_id": 1}]}
    if key == "sources":
        raw["stages"][1]["engine_input_source"] = [5]
    else:
        raw["edges"] = [{"from": 0, "to": 2}]
    with pytest.raises(ValueError, match="Unexpected rust_full|non-adjacent"):
        load_omni_transfer_config(config_dict=raw, native_edges=None if key == "unresolved" else physical_edges(stages))


@pytest.mark.parametrize("change", ["provider", "scope", "atomic", "selection", "added", "settings"])
def test_spec_hooks_cannot_mutate_transfer_or_materialized_bindings(native, monkeypatch, change):
    stages, transfer = _stages("covo_audio", False)

    def hook(stage, spec, stages, get_spec):
        if change == "added":
            transfer.connectors[("0", "2")] = deepcopy(transfer.connectors[("0", "1")])
        elif change == "selection":
            transfer.connectors[("0", "1")].extra["codec_chunk_frames"] = 67
        elif change == "provider":
            spec["name"] = "MooncakeStoreConnector"
        else:
            key = {"scope": "wakeup_scope", "atomic": "atomic_chunk_shm", "settings": "codec_chunk_frames"}[change]
            spec["extra"][key] = 67
        return spec

    monkeypatch.setattr(init, "_resolve_omni_metadata_hook", lambda _: hook)
    with pytest.raises(ValueError, match="changed during stage projection|Unexpected rust_full"):
        _project(stages, transfer)


@pytest.mark.asyncio
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("atomic", [False, True])
async def test_real_shm_middle_settings_and_peer_signatures(native, reverse, atomic):
    stages, _ = _stages("qwen3_omni_moe", file="qwen3_omni_duplex.yaml")
    first = _shm(
        atomic_chunk_shm=atomic, codec_chunk_frames=3, rust_send_slots=4, delivery_timeout_s=2, max_send_retries=1
    )
    second = _shm(
        atomic_chunk_shm=atomic, codec_chunk_frames=8, rust_send_slots=7, delivery_timeout_s=9, max_send_retries=6
    )
    raw = [{"stage_id": i, "output_connectors": {f"to_stage_{i + 1}": spec}} for i, spec in enumerate([first, second])]
    if reverse:
        raw.reverse()
    transfer = load_omni_transfer_config(config_dict={"stages": raw}, native_edges=physical_edges(stages))
    configs = _project(stages, transfer)
    options = [config.model_config.stage_connector_config["extra"] for config in configs]
    assert [x["codec_chunk_frames"] for x in options] == [3, 3, 8]
    assert [x["rust_send_slots"] for x in options] == [4, 7, 7]
    assert [x["delivery_timeout_s"] for x in options] == [2, 9, 9]
    assert [x["max_send_retries"] for x in options] == [1, 6, 6]
    assert all("runtime_links" not in opt for opt in options)
    with ExitStack() as stack:
        planes, pools = _open(stages, configs, stack)
        await verify_rust_full_stages(pools, local_stages=stages)
        reports = [plane.coverage()["providers"] for plane in planes]
        for index in (0, 1):
            sent = reports[index]["outbound"]
            assert sent == reports[index + 1]["inbound"]
            assert (sent["source"], sent["target"]) == (index, index + 1)
            assert sent["atomic"] is atomic
            # Check the direct runtime against the independently parsed SDK edge.
            edge: dict[str, Any] = {
                "source": index,
                "target": index + 1,
                "name": "SharedMemoryConnector",
                "extra": {"atomic_chunk_shm": atomic},
            }
            scope = options[index]["wakeup_scope"]
            typed = native.describe_runtime_links(index, scope, {"outbound": edge})["outbound"]
            assert sent["shared_sha256"] == typed["shared_sha256"]
            for changed_scope, changed_atomic in [(scope + "x", atomic), (scope, not atomic)]:
                edge["extra"]["atomic_chunk_shm"] = changed_atomic
                altered = native.describe_runtime_links(index, changed_scope, {"outbound": edge})["outbound"]
                assert sent["shared_sha256"] != altered["shared_sha256"]
        for key, bad in [
            ("source", True),
            ("atomic", int(atomic)),
            ("shared_sha256", "wrong"),
            ("target", 99),
            ("name", "store"),
        ]:
            live = pools[1].collective_rpc.return_value[0]["providers"]
            live["outbound"][key] = bad
            with pytest.raises(RuntimeError, match="provider"):
                await verify_rust_full_stages(pools, local_stages=stages)
            live["outbound"] = deepcopy(reports[1]["outbound"])
        del live["outbound"]
        with pytest.raises(RuntimeError, match="provider"):
            await verify_rust_full_stages(pools, local_stages=stages)


@pytest.mark.parametrize("setting,value", [("wakeup_scope", "different"), ("atomic_chunk_shm", True)])
def test_all_shm_middle_cannot_use_incompatible_settings(native, setting, value):
    stages, transfer = _stages("qwen3_omni_moe", file="qwen3_omni_duplex.yaml")
    for edge in transfer.connectors.values():
        edge.extra["atomic_chunk_shm"] = False
    transfer.connectors[("1", "2")].extra[setting] = value
    with pytest.raises(ValueError, match="cannot mix SHM"):
        _project(stages, transfer)


@pytest.mark.parametrize("typed_peer", [True, False])
def test_missing_pipeline_cannot_disable_verification_of_empty_projections(native, typed_peer):
    from vllm_omni.distributed.omni_connectors.utils.topology import verified_nodes

    stages, transfer = _stages("covo_audio", False)
    pools = [SimpleNamespace(stage_vllm_config=c) for c in _project(stages, transfer)]
    for pool in pools:
        del pool.stage_vllm_config.model_config.stage_connector_config[TOPOLOGY]
    missing = [stages[0] if typed_peer else SimpleNamespace(), SimpleNamespace(stage_pipeline_config=None)]
    with pytest.raises(ValueError, match="resolved pipeline"):
        verified_nodes(pools, local_stages=missing)
    with pytest.raises(ValueError, match="resolved pipeline"):
        physical_edges(missing)


@pytest.mark.parametrize("typed", [False, True])
def test_distributed_middle_uses_explicit_outbound_budget(native, typed):
    stages, _ = _stages("qwen3_omni_moe", True)
    raw = {
        "stages": [
            {
                "stage_id": 0,
                "output_connectors": {
                    "to_stage_1": _shm(
                        codec_chunk_frames=3,
                        rust_send_slots=2,
                        delivery_timeout_s=6,
                        max_send_retries=2,
                        rust_recv_slots=1024,
                    )
                },
            },
            {
                "stage_id": 1,
                "output_connectors": {
                    "to_stage_2": _shm(
                        codec_chunk_frames=7, rust_send_slots=5, delivery_timeout_s=9, rust_recv_slots=512
                    )
                },
            },
        ]
    }
    transfer = load_omni_transfer_config(config_dict=raw, deployment_scope="registered")
    spec = init.get_stage_connector_spec(transfer, 1, True, stage_config=stages[1] if typed else None)
    extra = spec["extra"]
    assert TOPOLOGY not in spec
    assert extra["codec_chunk_frames"] == 3 and extra["rust_recv_slots"] == 1024
    assert extra["rust_send_slots"] == 5 and extra["delivery_timeout_s"] == 9
    assert "max_send_retries" not in extra


@pytest.mark.parametrize("distributed", [False, True])
def test_engine_bootstrap_uses_local_graph_only_for_colocated_stages(native, monkeypatch, distributed):
    from concurrent.futures import Future
    from unittest.mock import Mock

    from vllm_omni.engine.omni_engine_base import OmniEngineBase
    from vllm_omni.engine.stage_runtime import DistStageRuntime, StageRuntime
    from vllm_omni.worker import rust_full

    verify = AsyncMock()
    monkeypatch.setattr(rust_full, "verify_rust_full_stages", verify)
    runtime = Mock(spec=DistStageRuntime if distributed else StageRuntime)
    runtime.sharing = None
    runtime.stage_metadata = []
    engine = Mock(
        _runtime=runtime,
        _weight_sharing_config=None,
        tracer_provider=None,
        stage_configs=[object()],
        stage_pools=[object()],
    )
    engine._create_orchestrator.return_value = SimpleNamespace(
        publish_stage_post_warmup_memory=AsyncMock(), run=AsyncMock()
    )
    future: Future[Any] = Future()
    OmniEngineBase._bootstrap_orchestrator(engine, 1, future)
    assert future.done() and not future.exception()
    verify.assert_awaited_once_with(engine.stage_pools, local_stages=() if distributed else engine.stage_configs)

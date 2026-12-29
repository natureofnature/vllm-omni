# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Resolved engine-only edges carry real scheduler prompts with no worker transport."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import torch

from tests.worker.test_rust_audio_codecs import _configuration
from tests.worker.test_rust_full import _output, _plane, _request, _runner
from vllm_omni.config.omni_config import VllmOmniConfig
from vllm_omni.config.pipeline_registry import resolve_pipeline_config
from vllm_omni.core.sched.output import OmniChunkRecvHandle
from vllm_omni.engine.orchestrator import StreamingInputState
from vllm_omni.engine.stage_engine_core_client import StageEngineCoreClientBase
from vllm_omni.engine.stage_init_utils import extract_stage_metadata_from_omni_stage_config
from vllm_omni.model_executor.stage_input_processors import higgs_audio_v2
from vllm_omni.worker import rust_full

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
PATH = higgs_audio_v2.__name__ + ".talker2code2wav"


@pytest.fixture
def native(monkeypatch):
    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", "rust_full")
    return pytest.importorskip("_omni_shm")


def _stages():
    pipeline = resolve_pipeline_config("higgs_audio_v2")
    config = VllmOmniConfig.from_pipeline_config(pipeline, cli_overrides={"async_chunk": False})
    pools = []
    for index in range(2):
        declared = config.stage_by_id(index)
        runtime = _configuration("higgs_audio_v2", index, False, {})
        model = runtime.model_config
        model.requires_full_payload_input = declared.model_config.requires_full_payload_input
        model.has_downstream_stages = declared.model_config.has_downstream_stages
        assert model.requires_full_payload_input is False
        assert model.custom_process_next_stage_input_func is declared.custom_process_next_stage_input_func is None
        del model.stage_connector_config
        pools.append(
            SimpleNamespace(
                stage_client=extract_stage_metadata_from_omni_stage_config(declared),
                stage_type="llm",
                stage_vllm_config=runtime,
                live_replica_ids=lambda: [0],
                collective_rpc=AsyncMock(),
            )
        )
    return pools


def _reject(*args, **kwargs):
    pytest.fail("unexpected Python input processor or worker transport")


def _source(data, finished=True):
    return SimpleNamespace(finished=finished, outputs=[SimpleNamespace(multimodal_output=data)])


def _process(pool, sources, context=None):
    return StageEngineCoreClientBase.process_engine_inputs(
        pool.stage_client, pool.stage_vllm_config, sources, streaming_context=context
    )


def _delta(native, before):
    return {k: v - before[k] for k, v in native.engine_edge_counts()[PATH].items()}


@pytest.mark.asyncio
async def test_no_transport_or_fake_worker_counters_for_scheduler_prompt(native, monkeypatch):
    pools = _stages()
    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_TRIPWIRES", "1")
    monkeypatch.setattr(rust_full, "_connector_extra", _reject)
    for name in ("Endpoint", "Producer", "ShmBackend", "NativeEndpoint", "encode_payload", "decode_payload"):
        if hasattr(native, name):
            monkeypatch.setattr(native, name, _reject)
    before = native.engine_edge_counts()[PATH]
    with ExitStack() as stack:
        for index, pool in enumerate(pools):
            plane = _plane(pool.stage_vllm_config, stack)
            plane.set_omni_connector_output_sink(_reject)
            plane.register_request(_request())
            assert not plane.pumps_alive()
            assert plane.recv_full_payload_inputs(None) is None
            assert plane.pop_local_stage_payload("r") is None
            with pytest.raises(ValueError, match="no incoming worker"):
                plane.register_receivers([OmniChunkRecvHandle("r", "s")])
            with pytest.raises(ValueError, match="no incoming worker"):
                plane.resume_chunk_receivers(["r"])
            with pytest.raises(RuntimeError, match="resumable"):
                plane.register_request(SimpleNamespace(resumable=True))

            if index == 0:
                runner = _runner(plane)
                output = _output(3)
                rows = output.pooler_output
                content = [{"codes": {"audio": torch.arange(88)}}]
                output.multimodal_outputs = content
                runner._reserve_native_data_plane_outputs(output)
                pending = runner._materialize_native_output(
                    SimpleNamespace(model_runner_output=output, get_output=lambda: output, copy_event=None)
                )
                stack.callback(runner._native_output_materializer.close)
                assert pending.get_output() is output
                assert output.pooler_output is rows and output.multimodal_outputs is content
                assert output.inter_stage_outputs is None
                assert not hasattr(output, "_rust_full_reservation")
            assert plane.request_terminal({"r"}) == 0
            plane.abort_requests({"r"})
            plane.drain_outputs()
            assert plane.release_shm_resources(["s"]) == 0
            report = plane.coverage()
            assert report["runtime"] == (index, "rust_full", None, None)
            assert report["producer"] is report["endpoint"] is None
            assert report["quiescent"] and report["outstanding"] == {}
            owners = report["owners"].copy()
            assert owners.pop("snapshot") == ("rust" if index == 0 else "none")
            assert set(owners.values()) == {"none"}
            assert report["execution"] == dict.fromkeys(["inbound", "outbound", "processor", "policy"])
            assert not any(report["tripwires"]["counts"].values())
            assert report["tripwires"]["enabled"]
            pool.collective_rpc.return_value = [report]

        await rust_full.verify_rust_full_stages(pools)
        assert native.engine_edge_counts()[PATH] == before
        sources = [_source(output.multimodal_outputs[0])]
        expected = higgs_audio_v2.talker2code2wav(sources)
        monkeypatch.setattr(higgs_audio_v2, "talker2code2wav", _reject)
        assert _process(pools[1], sources) == expected
        assert _delta(native, before) == {"attempts": 1, "succeeded": 1, "errors": 0}
        assert not any(plane.coverage()["tripwires"]["counts"].values())
        report = pools[0].collective_rpc.return_value[0]
        counts = report["tripwires"]["counts"]
        for malformed in (
            {},
            {"python_codec": 0},
            {**counts, "extra": 0},
            *({**counts, "python_codec": value} for value in (False, 0.0, "0", 1, None)),
        ):
            pools[0].collective_rpc.return_value = [{**report, "tripwires": {"enabled": True, "counts": malformed}}]
            with pytest.raises(RuntimeError, match="Invalid rust_full"):
                await rust_full.verify_rust_full_stages(pools)
        for field, value in (
            ("producer", {}),
            ("endpoint", {}),
            ("runtime", (0, "rust_full", "fake", True)),
            ("execution", {}),
            ("outstanding", {"queued": 0}),
            ("owners", {}),
        ):
            pools[0].collective_rpc.return_value = [{**report, field: value}]
            with pytest.raises(RuntimeError, match="Invalid rust_full"):
                await rust_full.verify_rust_full_stages(pools)
    with pytest.raises(RuntimeError, match="not running"):
        plane.coverage()


@pytest.mark.parametrize("shape", [(2, 8), (7, 8), (8, 8), (9, 8), (10, 8), (15, 8), (15, 4), (96,), (0, 8)])
def test_delay_reversal_clamping_and_short_codes(native, monkeypatch, shape):
    sink = _stages()[1]
    audio = torch.linspace(-120, 1350, torch.Size(shape).numel()).reshape(shape)
    sources = [
        _source(None, False),
        _source({"codes": {"audio": audio}}),
        _source({}),
        _source({"codes": {"audio": [1]}}),
    ]
    expected = higgs_audio_v2.talker2code2wav(sources)
    monkeypatch.setattr(PATH, _reject)
    before = native.engine_edge_counts()[PATH]
    context = StreamingInputState()
    assert _process(sink, sources, context) == expected
    assert not context.bridge_states
    assert _delta(native, before) == {"attempts": 1, "succeeded": 1, "errors": 0}


@pytest.mark.parametrize(
    "data,error",
    [
        (None, AttributeError),
        ({"codes": None}, AttributeError),
        ({"codes": {"audio": torch.ones(1, 2, 3)}}, ValueError),
        ({"codes": {"audio": torch.ones(7)}}, ValueError),
    ],
)
def test_invalid_then_independent_engine_inputs(native, data, error):
    sink = _stages()[1]
    sources = [_source({}), _source(data)]
    with pytest.raises(error):
        higgs_audio_v2.talker2code2wav(sources)
    context = StreamingInputState()
    before = native.engine_edge_counts()[PATH]
    with pytest.raises(error):
        _process(sink, sources, context)
    inputs = [[_source({"codes": {"audio": torch.full((11, 8), i)}})] for i in range(10)]
    with ThreadPoolExecutor(max_workers=3) as worker:
        outputs = list(worker.map(lambda batch: _process(sink, batch, context), inputs))
    assert outputs == [higgs_audio_v2.talker2code2wav(batch) for batch in inputs]
    assert _delta(native, before) == {"attempts": 11, "succeeded": 10, "errors": 1}
    assert not context.bridge_states


def test_stateless_context_rejects_undeclared_fields_without_storing_state(native):
    hook = _stages()[1].stage_client.custom_process_input_func
    assert hook.engine_only
    before = native.engine_edge_counts()[PATH]
    for enabled, snapshot, multimodal in ((True, None, False), (False, 3, False), (False, None, True)):
        context = StreamingInputState(enabled=enabled, new_prompt_len_snapshot=snapshot)
        with pytest.raises(ValueError, match="context"):
            hook([_source({})], requires_multimodal_data=multimodal, streaming_context=context)
        assert not context.bridge_states
    assert _delta(native, before) == {"attempts": 3, "succeeded": 0, "errors": 3}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "field,value",
    [
        ("engine_input_source", []),
        ("engine_input_source", [0, 1]),
        ("engine_input_source", [1]),
        ("requires_multimodal_data", True),
        ("custom_process_input_func", None),
        ("custom_process_input_func", rust_full.token_only),
        ("custom_process_input_func", rust_full.NativeInputProcessor(PATH)),
        ("custom_process_input_func", higgs_audio_v2.talker2code2wav),
    ],
)
async def test_invalid_logical_edge_rejected_before_worker_query(native, field, value):
    pools = _stages()
    pools[1].stage_client = SimpleNamespace(
        engine_input_source=[0], custom_process_input_func=rust_full.resolve_input_processor(PATH)
    )
    setattr(pools[1].stage_client, field, value)
    with pytest.raises(ValueError):
        await rust_full.verify_rust_full_stages(pools)
    pools[0].collective_rpc.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stage,field,value",
    [
        (0, "requires_full_payload_input", True),
        (1, "requires_full_payload_input", True),
        (0, "has_downstream_stages", False),
        (1, "has_downstream_stages", True),
        (0, "model_stage", "invalid"),
        (1, "worker_type", "ar"),
        (0, "async_chunk", True),
        (1, "async_chunk", True),
        (0, "custom_process_next_stage_input_func", PATH + "_async_chunk"),
    ],
)
async def test_mixed_carriers_and_worker_config_rejected_before_worker_query(native, stage, field, value):
    pools = _stages()
    setattr(pools[stage].stage_vllm_config.model_config, field, value)
    with pytest.raises(ValueError):
        await rust_full.verify_rust_full_stages(pools)
    pools[0].collective_rpc.assert_not_awaited()


def test_tripwire_coverage_requires_actual_counter_set(monkeypatch):
    from benchmarks.distributed.omni_connectors.qwen3_campaign import TRIPWIRES

    monkeypatch.delenv("VLLM_OMNI_CONNECTOR_TRIPWIRES", raising=False)
    counters = dict.fromkeys(TRIPWIRES, 0)
    assert rust_full._valid_probe({"enabled": False, "counts": {}})
    assert not rust_full._valid_probe({"enabled": False, "counts": counters})
    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_TRIPWIRES", "1")
    assert rust_full._valid_probe({"enabled": True, "counts": counters})
    for key in TRIPWIRES:
        incomplete = counters.copy()
        del incomplete[key]
        assert not rust_full._valid_probe({"enabled": True, "counts": incomplete})
        assert not rust_full._valid_probe({"enabled": True, "counts": {**counters, key: False}})


def test_actual_ar_rows_reach_higgs_prompt_without_transport(native, monkeypatch):
    from unittest.mock import MagicMock

    import numpy as np
    from vllm.sampling_params import RequestOutputKind
    from vllm.v1.engine import FinishReason

    from vllm_omni.outputs.mm_outputs import MultimodalPayload
    from vllm_omni.outputs.output_processor import OmniRequestState
    from vllm_omni.worker import omni_ar_model_runner as ar

    source, target = _stages()
    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_TRIPWIRES", "1")
    # This CPU worker needs no accelerator stream changes. Use the actual
    # OmniAsyncOutput copy and partition and per-request client accumulator.
    monkeypatch.setattr(torch.accelerator, "set_stream", lambda _: None)
    rows = torch.arange(104).reshape(-1, 8)
    state = object.__new__(OmniRequestState)
    state.detokenizer = None
    state.request_index = 0
    state.mm_accumulated = MultimodalPayload()
    state.output_kind = RequestOutputKind.FINAL_ONLY
    with ExitStack() as stack:
        plane = _plane(source.stage_vllm_config, stack)
        assert not plane._can_send
        runner = _runner(plane)
        plane.register_request(_request())
        for index, batch in enumerate(rows.split([3, 1, 7, 2])):
            output = _output(index)
            output.pooler_output = output.inter_stage_outputs = None
            n = len(batch)
            device_rows = batch.clone()
            ar_output = ar.OmniAsyncOutput(
                model_runner_output=output,
                sampler_output=SimpleNamespace(
                    sampled_token_ids=torch.tensor([[index]]),
                    sampling_mask_tensors=None,
                    logprobs_tensors=None,
                    num_nans=None,
                ),
                num_sampled_tokens=torch.tensor([1]),
                main_stream=MagicMock(),
                copy_stream=MagicMock(),
                copy_event=MagicMock(),
                input_batch=SimpleNamespace(query_start_loc_np=np.array([0, n]), num_scheduled_tokens=[n], num_reqs=1),
                async_chunk=False,
                engine_output_type="latent",
                multimodal_outputs={"codes": {"audio": device_rows}},
                native_snapshots=ar._snapshot_backend(runner),
            )
            device_rows.fill_(-1)
            runner._reserve_native_data_plane_outputs(output)
            pending = runner._materialize_native_output(ar_output)
            if not index:
                stack.callback(runner._native_output_materializer.close)
            assert pending.get_output() is output
            assert output.pooler_output and output.multimodal_outputs and output.inter_stage_outputs is None
            state.add_multimodal_tensor(output.multimodal_outputs[0], "latent")
        assert not any(plane.coverage()["tripwires"]["counts"].values())
    state._consolidate_multimodal_tensors()
    completion = state._new_completion_output([], FinishReason.STOP, None)
    assert torch.equal(completion.multimodal_output["codes"]["audio"], rows)
    sources = [SimpleNamespace(outputs=[completion], finished=True)]
    expected = higgs_audio_v2.talker2code2wav(sources)
    monkeypatch.setattr(PATH, _reject)
    assert _process(target, sources) == expected
    assert expected[0]["prompt_token_ids"]


def test_engine_only_shutdown_fences_blocked_host_copy(native, monkeypatch):
    import threading
    from unittest.mock import patch

    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    from tests.worker.test_rust_full import _bind, _init_cpu_runner
    from vllm_omni.worker.omni_model_runner import OmniGPUModelRunner

    config = _stages()[0].stage_vllm_config
    entered, release = threading.Event(), threading.Event()
    monkeypatch.setattr(rust_full, "_SHUTDOWN_S", 0.05)
    with (
        patch.object(GPUModelRunner, "__init__", _init_cpu_runner),
        patch.object(GPUModelRunner, "shutdown") as shutdown,
    ):
        runner = OmniGPUModelRunner(config)
        runner.model_state.intermediate_buffer = SimpleNamespace(buffers=[{}])
        runner.req_states = SimpleNamespace(req_id_to_index={"r": 0})
        _bind(runner)
        plane = runner._omni_data_plane
        plane.register_request(_request())
        output = _output(7)
        runner._reserve_native_data_plane_outputs(output)

        def delayed_copy():
            entered.set()
            assert release.wait(5)
            return output

        pending = runner._materialize_native_output(
            SimpleNamespace(copy_event=None, get_output=delayed_copy, model_runner_output=output)
        )
        try:
            assert entered.wait(2)
            with pytest.raises(TimeoutError, match="materializer"):
                runner.shutdown()
            assert plane._materializer_join.is_alive() and not plane.pumps_alive()
            shutdown.assert_not_called()
        finally:
            release.set()
            monkeypatch.setattr(rust_full, "_SHUTDOWN_S", 2.0)
            runner.shutdown()
        with pytest.raises(RuntimeError, match="stopped before output materialization"):
            pending.get_output()
        assert plane.stopped
        shutdown.assert_called_once()


def test_processor_routing_identity_and_first_failed_transform(native):
    hook = rust_full.resolve_input_processor(rust_full.TOKEN_ONLY)
    context = StreamingInputState(enabled=True)
    assert hook.__name__ == "thinker2talker_token_only"
    assert rust_full.resolve_input_processor(PATH).__name__ == "talker2code2wav"
    with pytest.raises(AttributeError):
        hook([SimpleNamespace()], streaming_context=context)
    assert not context.bridge_states
    assert hook([], streaming_context=context) == []
    assert isinstance(context.bridge_states[hook.path], native.InputPolicy)

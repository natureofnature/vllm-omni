# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Real rust_full MRv2 handoff, admission and shutdown with CPU tensor kernels."""

import subprocess
import sys
import threading
import time
import uuid
from contextlib import ExitStack, nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import torch
from vllm.v1.executor.uniproc_executor import UniProcExecutor
from vllm.v1.worker.gpu.model_runner import GPUModelRunner

from benchmarks.distributed.omni_connectors.worker_tripwires import WorkerTripwires
from tests.worker.test_rust_qwen3_policy import EOS, PROMPT, _model, _rows
from vllm_omni.core.sched.output import OmniChunkRecvHandle
from vllm_omni.engine.stage_engine_core_proc import _bind_native_data_plane_ready_sink
from vllm_omni.engine.stage_init_utils import _resolve_omni_metadata_hook
from vllm_omni.engine.stage_pool import StagePool
from vllm_omni.outputs import OmniModelRunnerOutput
from vllm_omni.worker.mixins import OmniWorkerMixin
from vllm_omni.worker.omni_model_runner import OmniGPUModelRunner
from vllm_omni.worker.rust_full import TOKEN_ONLY, RustFullDataPlane, token_only, verify_rust_full_stages

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture(autouse=True)
def native(monkeypatch):
    ext = pytest.importorskip("_omni_shm")
    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", "rust_full")
    return ext


def _config(stage, scope, atomic=True, streaming=True):
    model = _model()
    model.stage_id = stage
    model.model_stage = ("thinker", "talker", "code2wav")[stage]
    model.worker_type = "ar" if stage < 2 else "generation"
    model.async_chunk = streaming
    model.supports_resumable_speech = True
    model.supports_pending_generation = stage == 2
    model.stage_connector_config = {
        "name": "SharedMemoryConnector",
        "extra": {
            "wakeup_scope": scope,
            "stage_id": stage,
            "role": "receiver" if stage else "sender",
            "atomic_chunk_shm": atomic,
            "codec_chunk_frames": 1,
            "delivery_timeout_s": 3,
            "rust_send_slots": 1,
        },
    }
    if stage != 2:
        edge = ("thinker2talker", "talker2code2wav")[stage]
        mode = "async_chunk" if streaming else "full_payload"
        model.custom_process_next_stage_input_func = (
            f"vllm_omni.model_executor.stage_input_processors.qwen3_omni.{edge}_{mode}"
        )
    return SimpleNamespace(
        model_config=model,
        scheduler_config=SimpleNamespace(max_num_seqs=4),
        parallel_config=SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=1),
    )


def _plane(config, stack):
    plane = RustFullDataPlane(config, config.model_config)
    stack.callback(plane.close)
    plane.start()
    return plane


def _request():
    return SimpleNamespace(
        req_id="r",
        external_req_id="s",
        prompt_token_ids=list(PROMPT),
        client_index=2,
        sampling_params=SimpleNamespace(stop_token_ids=[EOS], _all_stop_token_ids={EOS}, min_tokens=0),
    )


def _output(value):
    rows = [{"codes.audio": torch.tensor([[value, value + 10]]), "meta.owned_frame": True}]
    return OmniModelRunnerOutput(
        req_ids=["r"],
        sampled_token_ids=[[value]],
        sampled_token_ids_materialized=True,
        prompt_logprobs_dict={},
        pooler_output=rows,
        inter_stage_outputs=rows,
    )


def _runner(plane):
    runner = object.__new__(OmniGPUModelRunner)
    runner._omni_data_plane = plane
    runner._native_output_materializer = None
    runner.device = None
    runner.vllm_config = SimpleNamespace(max_concurrent_batches=2)
    runner.model_state = SimpleNamespace(intermediate_buffer=SimpleNamespace(buffers=[{}]))
    runner.req_states = SimpleNamespace(req_id_to_index={"r": 0})
    return runner


def _until(predicate):
    end = time.monotonic() + 5
    while not predicate():
        if time.monotonic() > end:
            pytest.fail("rust_full worker did not make progress")
        time.sleep(0.002)


@pytest.mark.parametrize("atomic", [False, True])
@pytest.mark.parametrize("streaming", [False, True])
def test_real_runner_materialization_to_generation_and_terminal(streaming, atomic):
    scope = uuid.uuid4().hex
    with ExitStack() as stack:
        guard = WorkerTripwires(strict=True)
        stack.callback(guard.close)
        tx = _plane(_config(1, scope, atomic, streaming), stack)
        rx = _plane(_config(2, scope, atomic, streaming), stack)
        runner = _runner(tx)
        rx.register_receivers([OmniChunkRecvHandle("r", "s")])
        tx.register_request(_request())
        output = _output(3)
        runner._reserve_native_data_plane_outputs(output)
        assert tx.coverage()["producer"]["reserved"] == 1

        async_output = SimpleNamespace(model_runner_output=output, get_output=lambda: output, copy_event=None)
        pending = runner._materialize_native_output(async_output)
        stack.callback(runner._native_output_materializer.close)
        assert pending.get_output() is output
        assert not hasattr(output, "_rust_full_reservation")
        assert output.inter_stage_outputs is output.pooler_output is None
        tx.request_terminal({"r"})
        tx.drain_outputs()
        _until(lambda: rx.coverage()["endpoint"]["received"] >= 1)
        if not streaming:
            rx.register_receivers([OmniChunkRecvHandle("r", "s")])
            assert rx.recv_full_payload_inputs(None) is not None
        signals = rx.get_omni_connector_output()
        assert not signals.permanent_recv_failures
        assert signals.request_metadata["r"].prompt_token_ids == (3, 13)
        codes = rx.pop_local_stage_payload("r")["codes"]["audio"]
        assert list(codes) == [3, 13]
        if streaming:
            assert signals.chunk_ready_req_ids == {"r"}
            rx.update_pending_generation_recv_hold(["r"], set())
            _until(lambda: rx.coverage()["endpoint"]["received"] == 2)
            assert rx.get_omni_connector_output().chunk_finished_req_ids == {"r"}
        else:
            assert signals.stage_recv_req_ids == {"r"}
            rx.register_receivers([OmniChunkRecvHandle("r", "s")])
            assert rx.recv_full_payload_inputs(None) is None
            assert not rx.get_omni_connector_output().stage_recv_req_ids
            assert rx.coverage()["endpoint"]["authorized"] == rx.coverage()["endpoint"]["received"] == 1
        tx_counts, rx_counts = tx.coverage(), rx.coverage()
        assert tx_counts["producer"]["encoded"] == tx_counts["endpoint"]["sent"] == rx_counts["endpoint"]["decoded"]
        assert not any(guard.snapshot()["counts"].values())
        rx.abort_requests({"r"})
    assert not any(thread.is_alive() for owner in (tx, rx) for thread in owner._threads)


@pytest.mark.parametrize("failed_submit", [False, True])
def test_materializer_failure_settles_the_actual_reservation(failed_submit):
    with ExitStack() as stack:
        tx = _plane(_config(1, uuid.uuid4().hex), stack)
        runner = _runner(tx)
        tx.register_request(_request())
        output = _output(1)
        runner._reserve_native_data_plane_outputs(output)

        def fail(*args):
            raise ValueError("copy failed")

        async_output = SimpleNamespace(model_runner_output=output, get_output=fail, copy_event=None)
        if failed_submit:
            runner._native_output_materializer = SimpleNamespace(submit=fail)
        with pytest.raises(ValueError, match="copy failed"):
            pending = runner._materialize_native_output(async_output)
            stack.callback(runner._native_output_materializer.close)
            pending.get_output()
        _until(lambda: tx._producer.fault() is not None)
        assert "copy failed" in tx._producer.fault()
        with pytest.raises(RuntimeError):
            tx.close()
        assert not tx.pumps_alive()
        assert tx._producer.stats()["reserved"] == 0
        tx.close()  # The fault was already reported and both pumps joined.


def test_strict_binding_and_reentrant_scheduler_wake(native):
    with ExitStack() as stack:
        config = _config(1, uuid.uuid4().hex, streaming=False)
        rx = _plane(config, stack)
        worker = SimpleNamespace(model_runner=SimpleNamespace(_omni_data_plane=rx))
        executor = object.__new__(UniProcExecutor)
        executor.driver_worker = SimpleNamespace(worker=worker)
        executor.vllm_config = config
        received: list = []
        queue = SimpleNamespace(put_nowait=MagicMock())
        assert _bind_native_data_plane_ready_sink(
            executor, SimpleNamespace(enqueue_omni_connector_output=received.append), queue
        )
        rx.register_receivers([OmniChunkRecvHandle("r", "s", payload_sender_info=b"\xc1")])
        assert set(received[0].permanent_recv_failures) == {"r"}
        queue.put_nowait.assert_called_once()
        assert rx.attach_omni_connector_output(None) is None
        with pytest.raises(RuntimeError, match="scheduler sink"):
            _bind_native_data_plane_ready_sink(executor, object())
        assert not any(thread.is_alive() for thread in rx._threads)


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_all_workers_must_report_identical_compiled_extension_and_transport(streaming):
    scope = uuid.uuid4().hex
    pools = []
    with ExitStack() as stack:
        for stage in range(3):
            config = _config(stage, scope, streaming=streaming)
            plane = _plane(config, stack)
            plane.set_omni_connector_output_sink(lambda output: None)
            worker = SimpleNamespace(model_runner=SimpleNamespace(_omni_data_plane=plane))
            report = OmniWorkerMixin.get_omni_connector_coverage(worker)
            assert report["runtime"] == OmniWorkerMixin.get_omni_connector_runtime(worker)
            assert report["tripwires"]["enabled"] is False
            pools.append(
                SimpleNamespace(
                    stage_vllm_config=config,
                    stage_type="llm",
                    stage_client=SimpleNamespace(
                        engine_input_source=[stage - 1] if stage else [],
                        custom_process_input_func=token_only if stage == 1 and not streaming else None,
                    ),
                    live_replica_ids=lambda: [0],
                    collective_rpc=AsyncMock(return_value=[report]),
                )
            )
        await verify_rust_full_stages(pools)
        middle = pools[1].stage_client
        for name, value in (
            ("engine_input_source", [2]),
            ("custom_process_input_func", lambda: None),
            ("async_chunk_prewarm_payload_func", lambda: None),
        ):
            prior = getattr(middle, name, None)
            setattr(middle, name, value)
            with pytest.raises(ValueError):
                await verify_rust_full_stages(pools)
            setattr(middle, name, prior)
        for change in (
            {"extension_sha256": "wrong"},
            {"runtime": (2, "rust", scope, True)},
            {"sink_bound": False},
            {"snapshot_abi": 2},
            {"policy_abi": 2},
            {"execution": {"processor": "unsupported"}},
            {"owners": {"codec": "python"}},
            {"endpoint": {"quarantined": 0}},
            {"producer": {"running": 1}},
            {"tripwires": {"enabled": True, "counts": {}}},
        ):
            pools[-1].collective_rpc.return_value = [{**report, **change}]
            with pytest.raises(RuntimeError, match="stage 2"):
                await verify_rust_full_stages(pools)


def test_unsupported_worker_setup_never_enters_the_python_plane(native, monkeypatch):
    config = _config(1, uuid.uuid4().hex, streaming=False)
    model = config.model_config
    model.scheduling_metadata_adapter = "custom"
    with pytest.raises(ValueError, match="metadata adapter"):
        RustFullDataPlane(config, model)
    model.scheduling_metadata_adapter = None
    config.parallel_config.tensor_parallel_size = 2
    with pytest.raises(ValueError, match="TP=PP"):
        RustFullDataPlane(config, model)
    config.parallel_config.tensor_parallel_size = 1
    model.stage_connector_config["extra"]["implementation"] = "python"
    with pytest.raises(ValueError, match="native SHM"):
        RustFullDataPlane(config, model)
    model.stage_connector_config["extra"].pop("implementation")
    monkeypatch.delattr(native, "SnapshotPlan")
    with pytest.raises(RuntimeError, match="SnapshotPlan"):
        RustFullDataPlane(config, model)


def test_token_only_resolution_binds_native_policy_to_streaming_context(monkeypatch, native):
    from vllm_omni.model_executor.stage_input_processors import qwen3_omni

    source = SimpleNamespace(
        request_id="r",
        prompt_token_ids=PROMPT,
        outputs=[SimpleNamespace(cumulative_token_ids=[1, 2])],
        finished=True,
    )
    prompt = {"additional_information": {"speaker": ["Ethan"], "language": ["English"]}}
    expected = qwen3_omni.thinker2talker_token_only([source], prompt)
    monkeypatch.setattr(qwen3_omni, "thinker2talker_token_only", lambda *args: pytest.fail("legacy token-only"))
    before = native.input_policy_counts()[TOKEN_ONLY]
    processor = _resolve_omni_metadata_hook(TOKEN_ONLY)
    assert processor is token_only
    assert processor([source], prompt) == expected
    context = SimpleNamespace(enabled=True, bridge_states={}, new_prompt_len_snapshot=0)
    assert processor([source], prompt, streaming_context=context) == expected
    assert TOKEN_ONLY in context.bridge_states
    assert native.input_policy_counts()[TOKEN_ONLY] == before + 2


def test_only_admitted_wire_streams_enter_worker():
    from vllm_omni.engine.worker_stream import WorkerStream

    pool = SimpleNamespace(_worker_request_ids={})
    request = SimpleNamespace(request_id="logical", external_req_id="logical")
    with pytest.raises(ValueError, match="admission UUID"):
        StagePool._worker_request(pool, request, "logical")
    stream = WorkerStream("logical")
    with pytest.raises(ValueError, match="admission UUID"):
        StagePool._worker_request(pool, request, stream.wire)
    assert StagePool._worker_request(pool, request, stream).external_req_id == stream.wire


@pytest.mark.parametrize("atomic", [False, True])
@pytest.mark.parametrize("streaming", [False, True])
def test_three_stage_native_path_has_no_python_transport_callbacks(atomic, streaming):
    scope = uuid.uuid4().hex
    _exercise_three_stages([_config(i, scope, atomic, streaming) for i in range(3)], streaming)


def _exercise_three_stages(configs, streaming, *, authorize=None):
    with ExitStack() as stack:
        guard = WorkerTripwires(strict=True)
        stack.callback(guard.close)
        source, talker, audio = [_plane(config, stack) for config in configs]
        if authorize is not None:
            authorize(source._endpoint, talker._endpoint, audio._endpoint)
        for downstream in (talker, audio):
            downstream.register_receivers([OmniChunkRecvHandle("r", "s")])
        source.register_request(_request())
        for step, token in enumerate((12, 13, EOS)):
            rows = len(PROMPT) if step == 0 else 1
            hidden = _rows(rows, step)
            packet = {
                "hidden_states": {"layers": {0: hidden, 24: hidden + 1}},
                "embed.tts_bos": _rows(1, 101),
                "embed.tts_pad": _rows(1, 102),
                "embed.tts_eos": _rows(1, 103),
            }
            output = OmniModelRunnerOutput(
                req_ids=["r"],
                sampled_token_ids=[[token]],
                sampled_token_ids_materialized=True,
                prompt_logprobs_dict={},
                pooler_output=[packet],
                inter_stage_outputs=[packet],
            )
            source.reserve_output(output)
            source.publish_output(output)
        source.request_terminal({"r"})
        source.drain_outputs()
        assert not source.get_omni_connector_output().permanent_send_failures
        sent = source.coverage()["endpoint"]["sent"]
        assert sent > 0
        _until(lambda: talker.coverage()["endpoint"]["received"] == sent)
        if not streaming:
            assert talker.recv_full_payload_inputs(None) is not None
        assert "prefill" in talker.pop_local_stage_payload("r")["embed"]
        talker.register_request(_request())
        codec = _output(4)
        talker.reserve_output(codec)
        talker.publish_output(codec)
        talker.request_terminal({"r"})
        talker.drain_outputs()
        _until(lambda: audio.coverage()["endpoint"]["received"] == 1)
        if not streaming:
            assert audio.recv_full_payload_inputs(None) is not None
        assert audio.get_omni_connector_output().request_metadata["r"].prompt_token_ids == (4, 14)
        assert list(audio.pop_local_stage_payload("r")["codes"]["audio"]) == [4, 14]
        if streaming:
            audio.update_pending_generation_recv_hold(["r"], set())
            _until(lambda: audio.coverage()["endpoint"]["received"] == 2)
        for upstream, downstream in ((source, talker), (talker, audio)):
            tx, rx = upstream.coverage(), downstream.coverage()
            assert tx["producer"]["built"] >= 1
            execution = tx["execution"]
            assert execution["processor"] == tx["processor"]
            policy = execution["policy"]
            assert policy["emitted"] > 0 and policy["build_errors"] == 0
            assert policy["built"] == policy["emitted"] + policy["buffered"] == tx["producer"]["built"]
            sent = execution["outbound"]
            received = rx["execution"]["inbound"]
            assert sent["source"] == received["source"] == tx["runtime"][0]
            assert sent["target"] == received["target"] == rx["runtime"][0]
            assert sent["encoded"] == sent["submitted"] == sent["sent"] == received["received"] == received["decoded"]
            assert tx["producer"]["encoded"] == tx["endpoint"]["submitted"] == tx["endpoint"]["sent"]
            assert tx["endpoint"]["sent"] == rx["endpoint"]["decoded"] == rx["endpoint"]["received"]
        assert not any(guard.snapshot()["counts"].values())
        return [plane.coverage() for plane in (source, talker, audio)]


def test_tripwire_positive_control_and_restore(monkeypatch):
    from vllm_omni.worker import omni_ar_model_runner
    from vllm_omni.worker.omni_data_plane import OmniRunnerDataPlane

    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", "python")
    scope = uuid.uuid4().hex
    original = omni_ar_model_runner.partition_flat_payload
    with ExitStack() as stack:
        probe = WorkerTripwires(strict=False)
        stack.callback(probe.close)
        config = _config(1, scope)
        tx = OmniRunnerDataPlane(config, config.model_config)
        stack.callback(tx.close)
        config = _config(2, scope)
        rx = OmniRunnerDataPlane(config, config.model_config)
        stack.callback(rx.close)
        rx.register_receivers([OmniChunkRecvHandle("r", "s")])
        tx.register_request(_request())
        output = _output(6)
        tx.reserve_outputs(["r"])
        tx.publish_output(output)
        tx.drain_outputs()
        _until(lambda: rx.get_local_stage_payload("r") is not None)
        omni_ar_model_runner.partition_flat_payload({"codes.audio": torch.ones(1)}, ())
        assert all(count > 0 for count in probe.snapshot()["counts"].values()), probe.snapshot()
    assert omni_ar_model_runner.partition_flat_payload is original


@pytest.mark.parametrize("async_chunk", [False, True])
@pytest.mark.parametrize("strict", [False, True])
def test_partition_tripwire_static_methods(async_chunk, strict, monkeypatch):
    import numpy as np

    from vllm_omni.worker.omni_ar_model_runner import OmniARModelRunner

    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", "rust_full" if strict else "python")
    starts, scheduled = np.array([0, 2]), np.array([2])
    audio = torch.arange(6).reshape(2, 3)
    output = {"codes": {"audio": audio}}
    args: tuple
    if async_chunk:
        name = "_build_async_chunk_outputs_from_mm"
        args = (output, starts, scheduled, 1, 2)
    else:
        name = "_build_pooler_output_from_cpu"
        args = (None, output, starts, scheduled, 1)
    original = vars(OmniARModelRunner)[name]
    guard = WorkerTripwires(strict=strict)
    try:
        assert isinstance(vars(OmniARModelRunner)[name], staticmethod)
        runner = object.__new__(OmniARModelRunner)
        # Instance access must not insert an implicit self argument.
        build = getattr(runner, name)
        assert build is getattr(OmniARModelRunner, name)
        if strict:
            with pytest.raises(RuntimeError, match="python_snapshot.*" + name):
                build(*args)
        else:
            rows = build(*args)
            payload = rows[0][0] if async_chunk else rows[0]
            torch.testing.assert_close(payload["codes.audio"], audio)
        assert guard.snapshot()["counts"]["python_snapshot"] > 0
    finally:
        guard.close()
    assert vars(OmniARModelRunner)[name] is original


def test_tripwire_counts_even_a_swallowed_fallback():
    from vllm_omni.worker import omni_ar_model_runner

    guard = WorkerTripwires(strict=True)
    try:
        with pytest.raises(RuntimeError, match="python_snapshot"):
            omni_ar_model_runner.partition_flat_payload({}, ())
        assert guard.snapshot()["counts"]["python_snapshot"] == 1
    finally:
        guard.close()


def test_missing_native_frame_hook_closes_the_unbound_worker():
    with ExitStack() as stack:
        config = _config(1, uuid.uuid4().hex)
        plane = _plane(config, stack)
        runner = SimpleNamespace(_omni_data_plane=plane, model=SimpleNamespace(make_frame_finalizer=lambda: None))
        executor = object.__new__(UniProcExecutor)
        executor.driver_worker = SimpleNamespace(worker=SimpleNamespace(model_runner=runner))
        executor.vllm_config = config
        with pytest.raises(RuntimeError, match="frame finalizer"):
            _bind_native_data_plane_ready_sink(executor, SimpleNamespace(enqueue_omni_connector_output=lambda _: None))
        assert not any(thread.is_alive() for thread in plane._threads)


def test_foreign_stage_input_rejected_before_python_import():
    with pytest.raises(ValueError, match="stage input processor"):
        _resolve_omni_metadata_hook("untrusted.module.processor", stage_input=True)


def test_duplicate_reservation_cannot_orphan_the_first_token():
    with ExitStack() as stack:
        plane = _plane(_config(1, uuid.uuid4().hex), stack)
        plane.register_request(_request())
        output = _output(1)
        plane.reserve_output(output)
        with pytest.raises(RuntimeError, match="already owns"):
            plane.reserve_output(output)
        assert plane.coverage()["producer"]["reserved"] == 1
        plane.abort_requests({"r"})
        plane.publish_output(output)
        plane.drain_outputs()
        assert plane.coverage()["producer"]["reserved"] == 0


def _init_cpu_runner(runner, config):
    """Stand in only for the upstream CUDA device allocation."""
    runner.vllm_config = config
    runner.model_config = config.model_config
    runner.jit_warmup_registry = SimpleNamespace(activate=nullcontext)
    runner.model = SimpleNamespace(close=MagicMock())
    runner.use_aux_hidden_state_outputs = False
    runner.model_state = SimpleNamespace()
    runner.aux_output_connector = None
    runner.block_tables = MagicMock()
    runner.kv_connector = MagicMock()
    runner.device = None


def _bind(runner):
    executor = object.__new__(UniProcExecutor)
    executor.driver_worker = SimpleNamespace(worker=SimpleNamespace(model_runner=runner))
    executor.vllm_config = runner.vllm_config
    sink = MagicMock()
    assert _bind_native_data_plane_ready_sink(executor, SimpleNamespace(enqueue_omni_connector_output=sink))
    return sink


def _startup_error(phase):
    class FailingKV:
        def initialize_from_config(self, config):
            raise RuntimeError("injected KV failure")

    class Worker(OmniWorkerMixin, FailingKV):
        pass

    with patch.object(GPUModelRunner, "__init__", _init_cpu_runner), patch.object(GPUModelRunner, "load_model") as load:
        runner = OmniGPUModelRunner(_config(1, uuid.uuid4().hex))
        plane = runner._omni_data_plane
        if phase == "load":
            load.side_effect = RuntimeError("injected load failure")
        try:
            runner.load_model()
            worker = object.__new__(Worker)
            worker.model_runner = runner
            worker.initialize_from_config(None)
        finally:
            assert not plane.pumps_alive()
            assert not hasattr(plane, "_endpoint")
            assert plane._probe is None


@pytest.mark.parametrize("phase", ["load", "KV"])
def test_pre_binding_failure_exits_without_pumps_or_shm(phase, monkeypatch):
    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_TRIPWIRES", "1")
    script = f"from tests.worker.test_rust_full import _startup_error; _startup_error({phase!r})"
    result = subprocess.run([sys.executable, "-c", script], timeout=60, capture_output=True, text=True)
    assert result.returncode != 0
    assert result.stderr.rstrip().endswith(f"RuntimeError: injected {phase} failure"), result.stderr[-1000:]


def test_real_runner_lifecycle_binds_after_load_and_executes_no_forward(monkeypatch):
    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_TRIPWIRES", "1")
    config = _config(1, uuid.uuid4().hex, streaming=False)
    with (
        patch.object(GPUModelRunner, "__init__", _init_cpu_runner),
        patch.object(GPUModelRunner, "load_model"),
        patch.object(GPUModelRunner, "shutdown") as shutdown,
    ):
        runner = OmniGPUModelRunner(config)
        plane = runner._omni_data_plane
        try:
            runner.load_model()
            assert not plane.pumps_alive() and not hasattr(plane, "_endpoint")
            sink = _bind(runner)
            assert plane.coverage()["tripwires"]["enabled"]
            assert plane.coverage()["quiescent"]
            for method in (
                "_prefix_cache_step_begin",
                "finish_requests",
                "free_states",
                "add_requests",
                "update_requests",
                "_apply_encoder_input_updates",
            ):
                monkeypatch.setattr(runner, method, MagicMock())
            monkeypatch.setattr(runner, "_merge_ec_connector_no_forward", lambda _, output: output)
            runner.kv_connector.no_forward.return_value = None
            schedule = SimpleNamespace(
                scheduled_new_reqs=[],
                finished_req_ids=set(),
                pending_input_registrations=[OmniChunkRecvHandle("r", "s", payload_sender_info=b"\xc1")],
                num_scheduled_tokens={},
                total_num_scheduled_tokens=0,
            )
            runner.execute_model(schedule)
            assert set(sink.call_args.args[0].permanent_recv_failures) == {"r"}
            runner.kv_connector.no_forward.assert_called_once_with(schedule)
        finally:
            runner.shutdown()
        assert not plane.pumps_alive() and plane._probe is None
        runner.model.close.assert_called_once()
        shutdown.assert_called_once()


@pytest.mark.parametrize("atomic", [False, True])
def test_unresolved_reservation_gets_independent_stop_budget(native, monkeypatch, atomic):
    scope = uuid.uuid4().hex
    with ExitStack() as stack:
        plane = _plane(_config(1, scope, atomic), stack)
        peer = native.ShmBackend(scope, 2, atomic)
        stack.callback(peer.close)
        plane.register_request(_request())
        published = _output(1)
        plane.reserve_output(published)
        plane.publish_output(published)
        plane.drain_outputs()
        assert plane.coverage()["endpoint"]["sent"] == 1
        plane.reserve_output(_output(2))
        assert plane.coverage()["outstanding"]["reserved"] == 1
        monkeypatch.setattr("vllm_omni.worker.rust_full._SHUTDOWN_S", 0.1)
        with pytest.raises(TimeoutError, match="output queue timed out"):
            plane.close()
        assert not plane.pumps_alive()
        assert peer.claim("s_1_0")[0] == "miss"
        plane.close()


def test_incomplete_stop_is_retryable_and_retains_pump_owners(monkeypatch):
    gate = threading.Event()
    pump = RustFullDataPlane._pump

    def delayed_exit(self, target):
        pump(self, target)
        gate.wait(5)

    monkeypatch.setattr(RustFullDataPlane, "_pump", delayed_exit)
    monkeypatch.setattr("vllm_omni.worker.rust_full._SHUTDOWN_S", 0.1)
    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_TRIPWIRES", "1")
    with (
        patch.object(GPUModelRunner, "__init__", _init_cpu_runner),
        patch.object(GPUModelRunner, "shutdown") as shutdown,
    ):
        runner = OmniGPUModelRunner(_config(1, uuid.uuid4().hex))
        _bind(runner)
        plane = runner._omni_data_plane
        try:
            with pytest.raises(RuntimeError, match="running pump"):
                runner.shutdown()
            assert plane.pumps_alive() and plane._probe is not None
            runner.model.close.assert_not_called()
            shutdown.assert_not_called()
        finally:
            gate.set()
            runner.shutdown()
        assert not plane.pumps_alive() and plane._probe is None
        runner.model.close.assert_called_once()
        shutdown.assert_called_once()


@pytest.mark.parametrize("streaming", [False, True])
def test_shipped_qwen3_omni_metadata_resolves_native_processors(streaming):
    from vllm_omni.config.omni_config import VllmOmniConfig
    from vllm_omni.engine.stage_init_utils import extract_stage_metadata_from_omni_stage_config
    from vllm_omni.model_executor.models.qwen3_omni.pipeline import QWEN3_OMNI_PIPELINE

    config = VllmOmniConfig.from_pipeline_config(QWEN3_OMNI_PIPELINE, cli_overrides={"async_chunk": streaming})
    for index in range(3):
        stage = config.stage_by_id(index)
        metadata = extract_stage_metadata_from_omni_stage_config(stage)
        expected = token_only if index == 1 and not streaming else None
        assert metadata.custom_process_input_func is expected
        model = _config(index, "test", streaming=streaming).model_config
        assert stage.custom_process_next_stage_input_func == getattr(
            model, "custom_process_next_stage_input_func", None
        )


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_legacy_rpc_reports_actual_outstanding_work(monkeypatch, native, backend):
    from vllm_omni.worker.omni_data_plane import OmniRunnerDataPlane
    from vllm_omni.worker.rust_full import _digest

    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", backend)
    # Use a terminal receiver so abort never attempts an unpaired publication.
    config = _config(2, uuid.uuid4().hex)
    plane = OmniRunnerDataPlane(config, config.model_config)
    worker = object.__new__(OmniWorkerMixin)
    worker.model_runner = SimpleNamespace(_omni_data_plane=plane)
    try:
        _until(lambda: worker.get_omni_connector_coverage()["quiescent"])
        first = worker.get_omni_connector_coverage()
        assert first["runtime"][1] == backend and first["quiescent"]
        assert not any(first["outstanding"].values())
        if backend == "rust":
            assert first["extension_sha256"] == _digest(native)
            assert first["transport"] == {"accepted": 0, "discarded_claims": 0}
            plane.register_receivers([OmniChunkRecvHandle("r", "s")])
            _until(lambda: worker.get_omni_connector_coverage()["transport"]["accepted"] == 1)
            assert first["transport"]["accepted"] == 0
        else:
            assert "transport" not in first
        plane.register_request(_request())
        pending = worker.get_omni_connector_coverage()
        if backend == "rust":
            assert pending["transport"] == {"accepted": 1, "discarded_claims": 0}
        assert not pending["quiescent"] and pending["outstanding"]["active"] == 1
        plane.abort_requests({"r"})
        _until(lambda: worker.get_omni_connector_coverage()["quiescent"])
        assert not plane.get_omni_connector_output().permanent_send_failures
    finally:
        plane.close()


@pytest.mark.parametrize("streaming", [False, True])
def test_vllm_kernel_warmup_before_binding(monkeypatch, streaming):
    """Use vLLM's real prefill, cached decode, sample and cleanup schedules."""
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.worker.gpu.warmup import warmup_kernels

    from vllm_omni.worker import omni_ar_model_runner

    config = _config(1, uuid.uuid4().hex, streaming=streaming)
    config.is_mm_encoder_only = False
    config.num_scheduled_spec_tokens = config.num_lookahead_tokens = 0
    config.parallel_config.decode_context_parallel_size = 1
    config.scheduler_config.max_num_seqs = 1
    config.model_config.get_vocab_size = lambda: 32
    config.kv_transfer_config = None
    monkeypatch.setattr(GPUModelRunner, "__init__", _init_cpu_runner)
    monkeypatch.setattr(GPUModelRunner, "load_model", MagicMock())
    monkeypatch.setattr(GPUModelRunner, "shutdown", MagicMock())
    monkeypatch.setattr(torch.accelerator, "synchronize", MagicMock())
    runner = omni_ar_model_runner.OmniARModelRunner(config)
    plane = runner._omni_data_plane
    runner.scheduler_config = config.scheduler_config
    runner.max_num_tokens = runner.max_model_len = 32
    runner.decode_query_len = 1
    runner.kv_cache_config = SimpleNamespace(block_pool_ids=[], num_blocks=8, kv_cache_groups=[])
    runner.kv_block_zeroer = runner.speculator = runner.speculative_config = None
    runner.adaptive_verification = runner.rejection_sampler = runner.sampler = None
    runner.is_pooling_model = runner.is_encoder_decoder = runner.check_ep_fault = False
    runner.is_last_pp_rank = True
    runner.num_speculative_steps = 0
    runner.pp_handler = runner.execute_model_state = None
    runner.main_stream = runner.output_copy_stream = runner.eplb = MagicMock()
    runner.model.compute_logits = lambda h: h
    runner.model_state.postprocess_model_output = lambda *args: (torch.ones(1, 2), None)
    runner.req_states = MagicMock()
    runner.prompt_logprobs_worker = MagicMock()
    runner.kv_connector.add_kv_checksums = lambda output: output
    runner.kv_connector.no_forward.return_value = None
    for method in (
        "_handle_kv_transfer_pre",
        "_apply_hybrid_checkpoint_ops",
        "_prefix_cache_step_begin",
        "finish_requests",
        "free_states",
        "add_requests",
        "update_requests",
        "_apply_encoder_input_updates",
        "postprocess_sampled",
    ):
        monkeypatch.setattr(runner, method, MagicMock())
    monkeypatch.setattr(runner, "_merge_ec_connector_no_forward", lambda _, output: output)
    runner.sample = MagicMock(
        return_value=(SimpleNamespace(sampled_token_ids=torch.ones(1, 1)), torch.ones(1), torch.zeros(1))
    )
    monkeypatch.setattr(omni_ar_model_runner, "OmniAsyncOutput", lambda **kw: SimpleNamespace(**kw, copy_event=None))

    class DeviceForwardError(Exception):
        pass

    # Replace the GPU batch and forward only after the real runner's
    # pre-step and buffer synchronization have run with dummy_run=False.
    runner.gather_batch_req_state = MagicMock(side_effect=DeviceForwardError)
    seen = []
    samples = []

    def execute(schedule):
        if not schedule.total_num_scheduled_tokens:
            seen.append("cleanup")
            return runner.execute_model(schedule)
        seen.append("prefill" if schedule.scheduled_new_reqs else "decode")
        with pytest.raises(DeviceForwardError):
            runner.execute_model(schedule)
        runner.execute_model_state = SimpleNamespace(
            input_batch=SimpleNamespace(
                req_ids=list(schedule.num_scheduled_tokens),
                num_reqs=1,
                idx_mapping=torch.tensor([0]),
                query_start_loc=torch.tensor([0, schedule.total_num_scheduled_tokens]),
            ),
            hidden_states=torch.ones(1, 2),
            finished_req_ids=set(),
            ec_connector_output=None,
        )

    def sample(grammar):
        output = runner.sample_tokens(grammar)
        samples.append(output)
        assert not hasattr(output.model_runner_output, "_rust_full_reservation")
        assert output.finalize_output(output.model_runner_output) is output.model_runner_output

    try:
        runner.load_model()
        warmup_kernels(runner, execute, sample)
        assert seen == ["prefill", "decode", "cleanup"] and len(samples) == 2
        assert not plane.pumps_alive() and not hasattr(plane, "_endpoint")
        for request in ("_v2_mixed_warmup_decode_", "_context_warmup_0_"):
            schedule = SchedulerOutput.make_empty()
            schedule.finished_req_ids = {request}
            runner.execute_model(schedule)
        schedule = SchedulerOutput.make_empty()
        schedule.finished_req_ids = {"_warmup_0_", "real"}
        with pytest.raises(RuntimeError, match="before scheduler binding"):
            runner.execute_model(schedule)
        with pytest.raises(RuntimeError, match="before scheduler binding"):
            runner._reserve_native_data_plane_outputs(_output(1))
        _bind(runner)
        late = samples[0]
        assert late.finalize_output(late.model_runner_output) is late.model_runner_output
        assert plane.coverage()["quiescent"] and plane.coverage()["endpoint"]["sequence"] == 0
    finally:
        runner.shutdown()


@pytest.mark.parametrize("atomic", [False, True])
def test_runner_shutdown_fences_blocked_materialization_and_retries(native, monkeypatch, atomic):
    from vllm_omni.worker import rust_full

    entered, release = threading.Event(), threading.Event()
    scope = uuid.uuid4().hex
    config = _config(1, scope, atomic=atomic)
    monkeypatch.setattr(rust_full, "_SHUTDOWN_S", 0.05)
    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_TRIPWIRES", "1")
    peer = native.ShmBackend(scope, 2, atomic)
    with (
        patch.object(GPUModelRunner, "__init__", _init_cpu_runner),
        patch.object(GPUModelRunner, "shutdown") as shutdown,
        ExitStack() as stack,
    ):
        stack.callback(peer.close)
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
        worker = runner._native_output_materializer
        try:
            assert entered.wait(2)
            start = time.monotonic()
            with pytest.raises(TimeoutError, match="materializer"):
                runner.shutdown()
            assert time.monotonic() - start < 0.5
            assert not plane.pumps_alive() and plane._probe is not None
            assert plane._producer.stats()["reserved"] == 0
            assert runner._native_output_materializer is worker
            assert plane._materializer_join.is_alive()
            runner.model.close.assert_not_called()
            shutdown.assert_not_called()
        finally:
            release.set()
            monkeypatch.setattr(rust_full, "_SHUTDOWN_S", 2.0)
            runner.shutdown()
        with pytest.raises(RuntimeError, match="stopped before output materialization"):
            pending.get_output()
        assert plane._endpoint.counters()["submitted"] == 0
        assert peer.claim("s_1_0")[0] == "miss"
        assert runner._native_output_materializer is None
        assert plane._materializer_join is plane._probe is None
        runner.shutdown()
        runner.model.close.assert_called_once()
        shutdown.assert_called_once()


@pytest.mark.parametrize("atomic", [False, True])
@pytest.mark.parametrize("failure", ["prepare", "defer", "encode"])
def test_request_failure_count_survives_signal_drain(monkeypatch, atomic, failure):
    config = _config(1, uuid.uuid4().hex, atomic)
    extra = config.model_config.stage_connector_config["extra"]
    extra.update(talker_compact_frames=True, codec_chunk_frames=3 if failure != "encode" else 1)
    with ExitStack() as stack:
        plane = _plane(config, stack)
        plane.register_request(_request())
        output = _output(3)
        if failure == "prepare":
            output.inter_stage_outputs[0] = {"hidden_states.layer_invalid": torch.ones(1)}
        elif failure == "defer":
            output.inter_stage_outputs[0] = {"meta.owned_frame": True}
        else:

            def broken(*args, **kwargs):
                raise ValueError("injected encode failure")

            monkeypatch.setattr(torch.Tensor, "numpy", broken)
        plane.reserve_output(output)
        plane.publish_output(output)
        plane.request_terminal({"r"})
        plane.drain_outputs()
        signals = plane.get_omni_connector_output()
        assert set(signals.permanent_send_failures) == {"r"}
        assert not plane.get_omni_connector_output().permanent_send_failures
        report = plane.coverage()
        execution = report["execution"]
        assert report["producer"]["request_errors"] == execution["policy"]["request_errors"] == 1
        assert execution["policy"]["defer_errors"] == (failure == "defer")
        assert execution["outbound"]["request_errors"] == 1
        assert execution["outbound"]["submitted"] == execution["outbound"]["send_errors"] == 0
        assert report["endpoint"]["quarantined"] == 0

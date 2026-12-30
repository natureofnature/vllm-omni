# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""H3 tensor parallel leader selection and scheduler output ownership."""

from __future__ import annotations

from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
import torch
from vllm.v1.executor.multiproc_executor import MultiprocExecutor

from tests.model_executor.stage_input_processors.test_rust_diffusion import (
    BUILDER,
    _full_encoder_output,
    _runner_payload,
)
from tests.worker.test_rust_full import _config, _request
from tests.worker.test_rust_producer import _output
from vllm_omni.engine.stage_engine_core_proc import _bind_native_data_plane_ready_sink
from vllm_omni.worker.omni_model_runner import OmniGPUModelRunner
from vllm_omni.worker.rust_full import RustFullDataPlane

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture(autouse=True)
def native(monkeypatch):
    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", "rust_full")
    return pytest.importorskip("_omni_shm")


def sender_config(width=2):
    cfg = _config(0, uuid4().hex, streaming=False)
    cfg.parallel_config.tensor_parallel_size = width
    model = cfg.model_config
    model.model_stage = "encoder"
    model.custom_process_next_stage_input_func = BUILDER
    model.supports_resumable_speech = False
    model.stage_connector_config["rank_mapping"] = {"from_tp": width, "to_tp": 1}
    return cfg


def workers(stack, monkeypatch, cfg):
    width = cfg.parallel_config.tensor_parallel_size
    executor = MagicMock(spec=MultiprocExecutor)
    executor.vllm_config = cfg
    executor.world_size = executor.local_world_size = width
    executor.output_rank = 0
    runners = []
    for rank in range(width):
        group = SimpleNamespace(world_size=width, ranks=list(range(width)), rank=rank, rank_in_group=rank)
        monkeypatch.setattr("vllm.distributed.get_tp_group", lambda group=group: group)
        plane = RustFullDataPlane(cfg, cfg.model_config)
        stack.callback(plane.close)
        runner = object.__new__(OmniGPUModelRunner)
        runner.vllm_config = cfg
        runner.model_config = cfg.model_config
        runner._omni_data_plane = plane
        runner.get_model = lambda rank=rank: SimpleNamespace(_component_leader=rank == 0)
        runners.append(runner)

    def rpc(method, timeout):
        return [method(SimpleNamespace(model_runner=runner)) for runner in runners]

    executor.collective_rpc.side_effect = rpc
    return executor, runners


def start(executor):
    assert not _bind_native_data_plane_ready_sink(executor, SimpleNamespace())


@pytest.mark.parametrize("width", [2, 8])
def test_only_loaded_model_leader_owns_sender(monkeypatch, native, width):
    with ExitStack() as stack:
        executor, ranks = workers(stack, monkeypatch, sender_config(width))
        start(executor)
        for rank, runner in enumerate(ranks):
            plane = runner._omni_data_plane
            report = plane.coverage()
            assert (report["rank"], report["tp_size"]) == (rank, width)
            assert report["sink_bound"] is False
            assert not runner._uses_native_output_materializer()
            if rank == 0:
                assert report["pumps"] == 2 and report["producer"]["running"] == 1
                assert report["worker_source"]["async_chunk"] is False
            else:
                assert report["pumps"] == 0 and not hasattr(plane, "_endpoint") and not hasattr(plane, "_producer")
                assert set(report["owners"].values()) == {"none"}
                assert report["worker_source"] is report["execution"] is None
        request = _request()
        request.external_req_id = uuid4().hex
        request.additional_information = {"omni_return_stage_payload": True}
        for runner in ranks:
            runner._prepare_native_data_plane(SimpleNamespace(scheduled_new_reqs=[request]))
        leader = ranks[0]._omni_data_plane
        out = _output([_runner_payload(_full_encoder_output())], tokens=[[77]], full_payload_token_ranges={"r": (0, 4)})
        leader.reserve_output(out)
        leader.publish_output(out)
        step = SimpleNamespace(data_plane_terminal_req_ids={"r"}, finished_req_ids={"r"})
        for runner in ranks:
            runner._prepare_native_data_plane(step)
        assert all(runner._attach_native_data_plane_signals(None) is None for runner in ranks[1:])
        signals = ranks[0]._attach_native_data_plane_signals(None)
        frame = signals.omni_connector_output.stage_payloads["r"]
        value = native.decode_payload(frame)
        assert "encoder_output" in value
        assert bool(value["meta"]["finished"])
        assert ranks[0]._attach_native_data_plane_signals(None) is None


@pytest.mark.parametrize("problem", ["rank", "leader", "route", "output_rank", "world", "extension", "sends", "death"])
def test_unsafe_tp_binding_is_rejected_before_admission(monkeypatch, problem):
    cfg = sender_config()
    with ExitStack() as stack:
        executor, ranks = workers(stack, monkeypatch, cfg)
        if problem == "output_rank":
            executor.output_rank = 1
        elif problem == "world":
            executor.world_size = 3
        elif problem == "leader":
            ranks[1].get_model = lambda: SimpleNamespace(_component_leader=True)
        elif problem == "death":
            ranks[0]._omni_data_plane.close()
        else:
            original = executor.collective_rpc.side_effect

            def corrupt(method, timeout):
                replies = original(method, timeout)
                if method.__name__ == "_start_sender":
                    key = {"rank": "rank", "route": "worker_source", "extension": "extension_sha256", "sends": "pumps"}[
                        problem
                    ]
                    replies[1][key] = {"rank": 0, "route": {}, "extension": "0" * 64, "sends": 2}[problem]
                return replies

            executor.collective_rpc.side_effect = corrupt
        with pytest.raises(RuntimeError):
            start(executor)
        assert all(not runner._omni_data_plane.pumps_alive() for runner in ranks)


@pytest.mark.parametrize("problem", ["group", "dp", "pp", "mapping", "context"])
def test_unsafe_rank_group_never_opens_endpoint(monkeypatch, problem):
    cfg = sender_config()
    group = SimpleNamespace(world_size=2, rank=0, rank_in_group=0, ranks=[0, 1])
    monkeypatch.setattr("vllm.distributed.get_tp_group", lambda: group)
    if problem == "group":
        group.ranks = [0, 0]
    elif problem == "mapping":
        cfg.model_config.stage_connector_config["rank_mapping"]["from_tp"] = 4
    else:
        field = {
            "dp": "data_parallel_size",
            "pp": "pipeline_parallel_size",
            "context": "prefill_context_parallel_size",
        }[problem]
        setattr(cfg.parallel_config, field, 2)
    with pytest.raises(ValueError):
        RustFullDataPlane(cfg, cfg.model_config)


@pytest.mark.parametrize("malformed", [False, True])
def test_mp_terminal_waits_for_async_output_then_attaches_to_the_correct_step(monkeypatch, malformed):
    import time
    from concurrent.futures import ThreadPoolExecutor

    with ExitStack() as stack:
        executor, ranks = workers(stack, monkeypatch, sender_config())
        start(executor)
        runner = ranks[0]
        leader = runner._omni_data_plane
        request = _request()
        request.external_req_id = uuid4().hex
        request.additional_information = {"omni_return_stage_payload": True}
        leader.register_request(request)
        rows = _runner_payload(_full_encoder_output())
        if malformed:
            rows["hidden_states.output"] = torch.ones((4, 1, 1))
        out = _output([rows], tokens=[[77]], full_payload_token_ranges={"r": (0, 4)})
        leader.reserve_output(out)
        with ThreadPoolExecutor(max_workers=1) as pool:
            waiting = pool.submit(leader.request_terminal, {"r"})
            end = time.monotonic() + 3
            while leader._producer.stats()["queued"] < 2:
                assert time.monotonic() < end and not waiting.done()
                time.sleep(0.001)
            earlier = runner._finalize_native_data_plane_output(out)
            assert not earlier.omni_connector_output.stage_payloads
            assert not earlier.omni_connector_output.permanent_send_failures
            assert waiting.result(timeout=5) == 1
        current = _request()
        current.req_id = "second"
        current.external_req_id = uuid4().hex
        leader.register_request(current)
        second = _output(
            [_runner_payload(_full_encoder_output())],
            ids=["second"],
            tokens=[[77]],
            full_payload_token_ranges={"second": (0, 4)},
        )
        leader.reserve_output(second)
        result = runner._finalize_native_data_plane_output(second)
        signals = result.omni_connector_output
        if malformed:
            assert set(signals.permanent_send_failures) == {"r"} and not signals.stage_payloads
        else:
            assert set(signals.stage_payloads) == {"r"} and not signals.permanent_send_failures
        leader.abort_requests({"second"})
        assert runner._attach_native_data_plane_signals(None) is None


def test_reused_sender_id_does_not_deliver_aborted_async_output(monkeypatch, native):
    with ExitStack() as stack:
        executor, ranks = workers(stack, monkeypatch, sender_config())
        start(executor)
        leader = ranks[0]._omni_data_plane

        def prepare():
            req = _request()
            req.external_req_id = uuid4().hex
            req.additional_information = {"omni_return_stage_payload": True}
            leader.register_request(req)
            payload = _full_encoder_output()
            out = _output([_runner_payload(payload)], tokens=[[77]], full_payload_token_ranges={"r": (0, 4)})
            leader.reserve_output(out)
            return out, payload["hidden_states"]["output"]

        old, _ = prepare()
        leader.abort_requests({"r"})
        fresh, expected = prepare()
        ranks[1]._reserve_native_data_plane_outputs(fresh)
        # The follower cannot consume a leader's reservation or report signals.
        assert ranks[1]._finalize_native_data_plane_output(fresh) is fresh
        ranks[0]._finalize_native_data_plane_output(old)
        ranks[0]._finalize_native_data_plane_output(fresh)
        leader.request_terminal({"r"})
        payload = native.decode_payload(leader.get_omni_connector_output().stage_payloads["r"])
        torch.testing.assert_close(payload["encoder_output"]["hidden_states"]["output"], expected)
        assert not leader.get_omni_connector_output().permanent_send_failures


@pytest.mark.parametrize("problem", ["copy", "wrapper", "invalid"])
def test_mp_copy_failure_fences_unpublished_token(monkeypatch, problem):
    import time

    from vllm_omni.worker.omni_ar_model_runner import OmniAsyncOutput
    from vllm_omni.worker.rust_sender import sender_output

    with ExitStack() as stack:
        executor, ranks = workers(stack, monkeypatch, sender_config())
        start(executor)
        leader = ranks[0]._omni_data_plane
        leader.register_request(_request())
        output = _output([_runner_payload(_full_encoder_output())], tokens=[[77]])
        leader.reserve_output(output)
        async_output = object.__new__(OmniAsyncOutput)
        async_output.model_runner_output = output
        async_output.copy_event = MagicMock()
        async_output.copy_event.synchronize.side_effect = RuntimeError("host copy failed")

        def finalize():
            if problem == "wrapper":
                raise RuntimeError("output wrapper failed")
            if problem == "invalid":
                return None
            return async_output

        with pytest.raises(RuntimeError, match="host copy|wrapper failed|deferred"):
            sender_output(leader, output, finalize).get_output()
        now = time.monotonic()
        with pytest.raises(RuntimeError):
            leader.request_terminal({"r"})
        assert time.monotonic() - now < 1
        assert leader._endpoint.counters()["quarantined"]
        assert not leader._endpoint.counters()["sent"]
        with pytest.raises(RuntimeError):
            leader.close()
        assert not leader.pumps_alive() and leader._producer.stats()["reserved"] == 0
        leader.close()


def test_mp_terminal_timeout_fences_a_late_copy(monkeypatch):
    import time

    with ExitStack() as stack:
        cfg = sender_config()
        cfg.model_config.stage_connector_config["extra"]["delivery_timeout_s"] = 0.05
        executor, ranks = workers(stack, monkeypatch, cfg)
        start(executor)
        plane = ranks[0]._omni_data_plane
        plane.register_request(_request())
        out = _output([_runner_payload(_full_encoder_output())], tokens=[[77]])
        plane.reserve_output(out)
        now = time.monotonic()
        with pytest.raises(TimeoutError):
            plane.request_terminal({"r"})
        assert time.monotonic() - now < 1
        with pytest.raises(RuntimeError):
            plane.publish_output(out)
        assert not plane._endpoint.counters()["sent"]
        with pytest.raises(RuntimeError):
            plane.close()
        assert not plane.pumps_alive()


def test_startup_failure_preserves_original_exception_on_cleanup_error(monkeypatch):
    with ExitStack() as stack:
        executor, _ = workers(stack, monkeypatch, sender_config())
        executor.collective_rpc.side_effect = [RuntimeError("bad startup"), RuntimeError("bad cleanup")]
        with pytest.raises(RuntimeError, match="bad startup"):
            start(executor)


def test_sender_detects_pump_death_after_binding(monkeypatch):
    import time

    with ExitStack() as stack:
        executor, ranks = workers(stack, monkeypatch, sender_config())
        start(executor)
        plane = ranks[0]._omni_data_plane
        plane._producer.close()
        end = time.monotonic() + 3
        while all(t.is_alive() for t in plane._threads):
            assert time.monotonic() < end
            time.sleep(0.001)
        with pytest.raises(RuntimeError):
            plane.coverage()
        with pytest.raises(RuntimeError):
            plane.request_terminal({"r"})
        with pytest.raises(RuntimeError):
            plane.close()
        assert not plane.pumps_alive()


@pytest.mark.parametrize("discard", [True, False])
@pytest.mark.parametrize("first", ["A", "B"])
def test_tp_terminal_only_waits_for_its_live_cohorts(monkeypatch, discard, first):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    with ExitStack() as stack:
        cfg = sender_config()
        cfg.model_config.stage_connector_config["extra"]["delivery_timeout_s"] = 0.2
        executor, ranks = workers(stack, monkeypatch, cfg)
        start(executor)
        runner = ranks[0]
        plane = runner._omni_data_plane
        outputs = {}
        for name in (first, "B" if first == "A" else "A"):
            req = _request()
            req.req_id = name
            req.external_req_id = uuid4().hex
            req.additional_information = {"omni_return_stage_payload": True}
            plane.register_request(req)
            outputs[name] = out = _output(
                [_runner_payload(_full_encoder_output())],
                ids=[name],
                tokens=[[77]],
                full_payload_token_ranges={name: (0, 4)},
            )
            plane.reserve_output(out)
            if name == "A":
                plane.publish_output(out)
        step = SimpleNamespace(
            total_num_scheduled_tokens=0,
            data_plane_terminal_req_ids={"A"},
            finished_req_ids={"A", "B"} if discard else {"A"},
            discarded_req_ids={"B"} if discard else set(),
        )
        delayed = plane.cohort(outputs["B"])
        aborted = Event()
        original = plane.abort_requests

        def abort(ids):
            original(ids)
            aborted.set()

        monkeypatch.setattr(plane, "abort_requests", abort)
        with ThreadPoolExecutor(max_workers=1) as pool:

            def late_failure():
                assert aborted.wait(timeout=1)
                delayed.fail("discarded copy failed")

            failure = pool.submit(late_failure) if discard and first == "A" else None
            runner._prepare_native_data_plane(step)
            if failure is not None:
                failure.result(timeout=1)
        signals = plane.get_omni_connector_output()
        assert set(signals.stage_payloads) == {"A"}
        assert not signals.permanent_send_failures
        if discard:
            if failure is None:
                delayed.fail("already discarded")
        else:
            delayed.publish_output(outputs["B"])
            assert plane.request_terminal({"B"}) == 1
            assert set(plane.get_omni_connector_output().stage_payloads) == {"B"}
        plane.drain_outputs()
        assert plane._producer.stats()["active"] == 0
        assert plane._endpoint.counters()["quarantined"] == 0


def _register_inline(plane, *ids):
    for name in ids:
        request = _request()
        request.req_id = name
        request.external_req_id = uuid4().hex
        request.additional_information = {"omni_return_stage_payload": True}
        plane.register_request(request)


def _reserve_inline(plane, *ids):
    out = _output(
        [_runner_payload(_full_encoder_output()) for _ in ids],
        ids=list(ids),
        tokens=[[77] for _ in ids],
        full_payload_token_ranges=dict.fromkeys(ids, (0, 4)),
    )
    plane.reserve_output(out)
    return out


def _inline_output(plane, *ids):
    _register_inline(plane, *ids)
    plane.drain_outputs()
    return _reserve_inline(plane, *ids)


def test_shared_host_copy_must_complete_before_terminal_even_after_peer_abort(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    from tests.worker.test_rust_producer import _wait

    with ExitStack() as stack:
        executor, ranks = workers(stack, monkeypatch, sender_config())
        start(executor)
        runner = ranks[0]
        plane = runner._omni_data_plane
        out = _inline_output(plane, "A", "B")
        plane.abort_requests({"B"})
        # Retirement itself adds a command. Wait for it to leave the FIFO
        # before using queue depth to detect admission of the first terminal.
        _wait(lambda: plane._producer.stats()["queued"] == 1)
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(plane.request_terminal, {"A"})
            _wait(lambda: plane._producer.stats()["queued"] == 2)
            assert not first.done()
            duplicate = pool.submit(plane.request_terminal, {"A"})
            _wait(lambda: duplicate.running() or duplicate.done())
            assert not duplicate.done()
            assert not plane.get_omni_connector_output().stage_payloads
            plane.publish_output(out)
            assert first.result(timeout=3) == 1
            assert duplicate.result(timeout=3) == 0
        assert set(plane.get_omni_connector_output().stage_payloads) == {"A"}
        plane.drain_outputs()
        assert plane._producer.stats()["reserved"] == 0


def test_replaced_terminal_waiter_never_joins_successor(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    from tests.worker.test_rust_producer import _wait

    with ExitStack() as stack:
        executor, ranks = workers(stack, monkeypatch, sender_config())
        start(executor)
        plane = ranks[0]._omni_data_plane
        old = _inline_output(plane, "r")
        with ThreadPoolExecutor(max_workers=1) as pool:
            waiting = pool.submit(plane.request_terminal, {"r"})
            _wait(lambda: plane._producer.stats()["queued"] == 2)
            fresh = _inline_output(plane, "r")
            assert waiting.result(timeout=1) == 1
        plane.publish_output(old)
        assert not plane.get_omni_connector_output().stage_payloads
        plane.publish_output(fresh)
        assert plane.request_terminal({"r"}) == 1
        assert set(plane.get_omni_connector_output().stage_payloads) == {"r"}


@pytest.mark.parametrize("shared", [False, True], ids=["common-terminal", "common-output"])
@pytest.mark.parametrize("replace", [False, True], ids=["abort", "reuse"])
def test_retiring_peer_releases_unrelated_terminal_while_copy_stays_live(monkeypatch, shared, replace):
    from concurrent.futures import ThreadPoolExecutor

    from tests.worker.test_rust_producer import _wait

    with ExitStack() as stack:
        cfg = sender_config()
        cfg.model_config.stage_connector_config["extra"]["delivery_timeout_s"] = 0.35
        executor, ranks = workers(stack, monkeypatch, cfg)
        start(executor)
        plane = ranks[0]._omni_data_plane
        _register_inline(plane, "A", "B", "C")
        if not shared:
            plane.publish_output(_reserve_inline(plane, "A"))
        plane.drain_outputs()
        held = _reserve_inline(plane, "B", "C")
        if shared:
            plane.publish_output(_reserve_inline(plane, "A", "B"))
        with ThreadPoolExecutor(max_workers=1) as pool:
            waiting = pool.submit(plane.request_terminal, {"A"} if shared else {"A", "B"})
            _wait(lambda: plane._producer.stats()["queued"] == (3 if shared else 2))
            assert not waiting.done()
            if replace:
                _register_inline(plane, "B")
            else:
                plane.abort_requests({"B"})
            assert waiting.result(timeout=1) == (1 if shared else 2)
        assert set(plane.get_omni_connector_output().stage_payloads) == {"A"}
        assert plane._producer.stats()["reserved"] == 1
        plane.publish_output(held)
        assert plane.request_terminal({"C"}) == 1
        assert set(plane.get_omni_connector_output().stage_payloads) == {"C"}
        if replace:
            plane.publish_output(_reserve_inline(plane, "B"))
            assert plane.request_terminal({"B"}) == 1
            assert set(plane.get_omni_connector_output().stage_payloads) == {"B"}
        plane.drain_outputs()
        assert not plane._endpoint.counters()["quarantined"]
        assert not plane._producer.stats()["active"]

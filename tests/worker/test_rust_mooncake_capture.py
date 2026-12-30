# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Joint Mooncake KV/HS capture rewrite with real CPU tensors and SHM endpoints."""

from contextlib import ExitStack, closing
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
import torch

from tests.distributed import test_mooncake_connector as store
from tests.worker import test_mooncake_capture as moon
from tests.worker import test_omni_ar_model_runner as ar
from tests.worker import test_rust_full as planes
from tests.worker import test_rust_producer as producer
from tests.worker.test_connector_batch import _ENV, _pair
from tests.worker.test_full_payload_receive import _register
from tests.worker.test_rust_connector import _until
from tests.worker.test_rust_full import _config
from tests.worker.test_rust_qwen3_policy import _model
from vllm_omni.distributed.kv_transfer.mooncake.thinker_captures import RequestHS
from vllm_omni.model_executor.stage_input_processors import qwen3_omni
from vllm_omni.worker import rust_full
from vllm_omni.worker.mooncake_capture import CaptureRequestContext, MooncakeOutputRewrite
from vllm_omni.worker.prefix_cache import MRv2PrefixCacheMixin, PrefixCacheRewrite

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
two_request_ar_runner = ar.two_request_ar_runner
connector = store.connector
start = producer.start
KEYS = ("hidden_states.layer_0", "hidden_states.layer_24")
BATCH = (CaptureRequestContext(0, "a", "attempt-a", 4, 6), CaptureRequestContext(1, "b", "attempt-b", 0, 8))


@pytest.fixture
def native():
    return pytest.importorskip("_omni_shm")


@pytest.fixture(params=["python", "rust_full"])
def snapshots(request):
    return request.getfixturevalue("native") if request.param == "rust_full" else None


def _unexpected(*args, **kwargs):
    pytest.fail("wrong Mooncake rewrite backend")


@pytest.mark.parametrize("key,value", [("MOONCAKE_CAPTURE_API_VERSION", True), ("rewrite_mooncake_captures", None)])
def test_missing_native_api_at_startup(native, monkeypatch, key, value):
    monkeypatch.setattr(native, key, value)
    config = _config(0, uuid4().hex)
    with pytest.raises(RuntimeError, match="Incompatible rust_full extension .*([Mm]ooncake|capture)"):
        rust_full.RustFullDataPlane(config, config.model_config)


def _bind(runner):
    capture = moon.CaptureConnector()
    capture.prefix = None
    config, batch = moon._runner_batch(capture)
    runner.vllm_config.kv_transfer_config = config.vllm_config.kv_transfer_config
    runner.kv_connector.kv_connector = capture
    runner.execute_model_state.input_batch.idx_mapping_np = batch.idx_mapping_np
    runner.execute_model_state.input_batch.num_computed_tokens_np = batch.num_computed_tokens_np
    return capture


@pytest.mark.parametrize("mode", ["thinker", "full"])
def test_qwen_runner_native_only(native, monkeypatch, two_request_ar_runner, mode):
    runner = two_request_ar_runner
    capture = _bind(runner)
    monkeypatch.setattr(MooncakeOutputRewrite, "_apply_python", _unexpected)
    ar._exercise_native_qwen_snapshot(runner, monkeypatch, mode, gpu=False)
    assert [args[:3] for args in capture.calls] == [("a", "attempt-a", 10), ("b", "attempt-b", 20)]


@pytest.mark.parametrize("backend", ["python", "python_batch", "rust_helper", "rust"])
@pytest.mark.parametrize("enabled", [True, False])
def test_reference_dispatch(native, monkeypatch, two_request_ar_runner, backend, enabled):
    runner = two_request_ar_runner
    capture = _bind(runner)
    runner._omni_data_plane = SimpleNamespace(backend=backend)
    runner._materialize_native_output = lambda out: out
    runner.sampler = object()
    monkeypatch.setattr(native, "rewrite_mooncake_captures", _unexpected)
    if not enabled:
        runner.vllm_config.kv_transfer_config = None
        monkeypatch.setattr(capture, "current_attempt", _unexpected)
        monkeypatch.setattr(MooncakeOutputRewrite, "_apply_python", _unexpected)
    runner.sample_tokens(None)
    finish = ar.omni_ar_model_runner.OmniAsyncOutput.call_args.kwargs["finalize_output"]
    output = moon._output()
    if finish is not None:
        finish(output)
    assert len(capture.calls) == (2 if enabled else 0)
    assert output.full_payload_prefix_cache_keys is None


@pytest.mark.parametrize("channel", ["same_list", "same_row", "separate", "partial", "missing", "sibling"])
def test_channels_and_stamps(snapshots, channel):
    c = moon.CaptureConnector()
    out = moon._output(aliased=channel == "same_list")
    channels = [out.inter_stage_outputs, out.pooler_output, out.multimodal_outputs]
    if channel == "same_row":
        out.pooler_output[0] = out.inter_stage_outputs[0]
    if channel == "partial":
        del out.inter_stage_outputs[0][KEYS[0]]
        out.multimodal_outputs[0] = None
    if channel == "missing":
        out.pooler_output = []
        out.multimodal_outputs = None
        channels = channels[:1]
    if channel == "sibling":
        out.inter_stage_outputs[1] = out.inter_stage_outputs[0]
    untouched = out.inter_stage_outputs[1]
    old = untouched[KEYS[0]]
    original = {"a": frozenset({"hidden"}), "b": frozenset({"unchanged"})}
    out.full_payload_prefix_cache_keys = original
    MooncakeOutputRewrite(c, BATCH).apply(out, snapshots=snapshots)
    assert len(c.calls) == 2
    assert out.inter_stage_outputs[1] is untouched and untouched[KEYS[0]] is old
    for target in channels:
        if target[0]:
            assert target[0][KEYS[1]] is out.inter_stage_outputs[0][KEYS[1]]
            assert target[0][KEYS[1]].shape == (6, 2)
    if channel == "partial":
        assert KEYS[0] not in out.inter_stage_outputs[0]
    assert out.full_payload_prefix_cache_keys == {"a": frozenset({"hidden", *KEYS}), "b": original["b"]}
    assert original["a"] == frozenset({"hidden"})


@pytest.mark.parametrize("bad", ["missing", "type", "device", "rank", "callback", "stale", "cancelled", "model"])
def test_row_errors_keep_healthy_sibling(snapshots, bad):
    c = moon.CaptureConnector()
    out = moon._output(aliased=False)
    out.request_errors = {"prior": "recorded"}
    if bad == "missing":
        for ch in (out.inter_stage_outputs, out.pooler_output, out.multimodal_outputs):
            del ch[0][KEYS[1]]
    elif bad in ("type", "stale"):
        # The second channel is valid. The first complete channel is authoritative.
        out.inter_stage_outputs[0][KEYS[0]] = "not a tensor"
        if bad == "stale":
            c.attempts["a"] = "new"
    elif bad == "device":
        out.inter_stage_outputs[0][KEYS[1]] = torch.empty(1, device="meta")
    elif bad == "rank":
        out.inter_stage_outputs[0][KEYS[0]] = torch.tensor(1.0)
    elif bad == "callback":
        real = c.capture_step

        def fail(req, *rest):
            if req == "a":
                raise ValueError("capture invalid")
            return real(req, *rest)

        c.capture_step = fail
    elif bad == "cancelled":
        del c.attempts["a"]
    else:
        out.request_errors["a"] = "previous"
    MooncakeOutputRewrite(c, BATCH).apply(out, snapshots=snapshots)
    assert out.request_errors["prior"] == "recorded" and "b" not in out.request_errors
    if bad == "model":
        assert out.request_errors["a"] == "previous" and out.sampled_token_ids[0] == [7]
    else:
        assert ("a" in out.request_errors) == (bad not in ("stale", "cancelled"))
        assert out.sampled_token_ids == [[], [8]]
        for ch in (out.inter_stage_outputs, out.pooler_output, out.multimodal_outputs):
            assert ch[0] == {} and ch[1][KEYS[0]].shape[0] == 2
    assert [args[0] for args in c.calls] == (["a", "b"] if bad == "cancelled" else ["b"])


@pytest.mark.parametrize("failure", ["missing", "unexpected", "prefix"])
def test_fatal_error_consumes_pending_prefix_once(snapshots, failure):
    c = moon.CaptureConnector()
    external = MooncakeOutputRewrite(c, BATCH)
    out = moon._output(aliased=False)
    calls = []
    completed = c.capture_step
    original = out.inter_stage_outputs[1][KEYS[0]]

    def capture(req, *args):
        calls.append(req)
        if req == "b":
            assert out.inter_stage_outputs[0][KEYS[0]].shape[0] == 6
            if failure == "missing":
                return {"embedding": torch.zeros(3, 2)}
            if failure == "unexpected":
                raise RuntimeError("model error")
        return completed(req, *args)

    def materialize(step, requests, *, include_uncached):
        calls.append(("materialize", step))
        raise RuntimeError("cache error")

    c.capture_step = capture
    cache = SimpleNamespace(materialize=materialize, discard_step=lambda i: calls.append(("discard", i)))
    prefix = PrefixCacheRewrite(cache, 5, ((0, "a"),))
    base = MRv2PrefixCacheMixin._prefix_cache_output_finalizer(prefix, _unexpected, mergeable=True, snapshots=snapshots)
    finish = external.finalize(base, snapshots=snapshots, prefix=prefix)
    with pytest.raises(KeyError if failure == "missing" else RuntimeError):
        finish(out)
    assert out.inter_stage_outputs[1][KEYS[0]] is original
    with pytest.raises(RuntimeError, match="already consumed"):
        finish(out)
    with pytest.raises(RuntimeError, match="already consumed"):
        prefix.discard()
    assert calls == ["a", "b", ("materialize" if failure == "prefix" else "discard", 5)]


def test_adjusted_key_only_no_early_or_late_authorization(snapshots):
    c = moon.CaptureConnector()
    out = moon._output()
    old = out.inter_stage_outputs[0]
    embedding, hidden = (old[key] for key in KEYS)
    longer = torch.cat((embedding, embedding))

    def capture(req, attempt, first, prompt, tensors):
        assert (req, attempt, first, prompt) == ("a", "attempt-a", 4, 6)
        assert tensors["embedding"] is embedding and tensors["hidden"] is hidden
        return {"embedding": longer, "hidden": hidden}

    c.capture_step = capture
    c.current_attempt = _unexpected
    MooncakeOutputRewrite(c, BATCH[:1]).apply(out, snapshots=snapshots)
    assert out.full_payload_prefix_cache_keys == {"a": frozenset({KEYS[0]})}
    assert old[KEYS[0]] is longer and old[KEYS[1]] is hidden


def test_fatal_capture_settles_materializer_reservation(native, monkeypatch):
    monkeypatch.setenv(_ENV, "rust_full")
    monkeypatch.setattr(torch.accelerator, "set_stream", lambda _: None)

    def fail(*args):
        raise RuntimeError("capture failed")

    with ExitStack() as stack:
        tx = planes._plane(_config(0, uuid4().hex, streaming=False), stack)
        runner = planes._runner(tx)
        tx.register_request(planes._request())
        out = _step("r", 0, 5)
        capture = SimpleNamespace(hidden_layer=24, capture_step=fail)
        rewrite = MooncakeOutputRewrite(capture, (CaptureRequestContext(0, "r", "old", 0, 9),))
        sampler = ar.SamplerOutput(
            torch.tensor([[100]]), None, None, torch.ones(1, dtype=torch.long), torch.zeros(1, dtype=torch.long)
        )
        staged = ar.OmniAsyncOutput(
            out,
            sampler,
            sampler.num_sampled,
            MagicMock(),
            MagicMock(),
            copy_event=ar._FakeEvent(),
            finalize_output=rewrite.finalize(None, snapshots=native),
        )
        runner._reserve_native_data_plane_outputs(out)
        assert tx._producer.stats()["reserved"] == 1
        pending = runner._materialize_native_output(staged)
        stack.callback(runner._native_output_materializer.close)
        with pytest.raises(RuntimeError, match="capture failed"):
            pending.get_output()
        _until(lambda: tx._producer.fault() is not None)
        with pytest.raises(RuntimeError, match="capture failed"):
            tx.drain_outputs()
        with pytest.raises(RuntimeError, match="capture failed"):
            tx.close()
        assert not tx.pumps_alive() and tx._producer.stats()["reserved"] == 0
        tx.close()


def _transition(connector, old, *, finished=False, replacement=True):
    connector.bind_connector_metadata(
        store.joint_metadata(
            omni_retired={old.req_id},
            omni_cancelled={old.req_id},
            omni_finished={old.req_id} if finished else set(),
            omni_attempts={old.req_id: "next"} if replacement else {},
            requests=[store.capture_meta(old)] if replacement else [],
        )
    )


def _step(req, first, end, offset=0):
    values = store.captures(first, end)
    payload = {
        KEYS[0]: values["embedding"] + offset,
        KEYS[1]: values["hidden"] + offset,
        "hidden": values["embedding"] + 1000,
        **{k: torch.full((1, 3), first) for k in qwen3_omni._FULL_PAYLOAD_REPLACE_KEYS},
    }
    return producer._output([payload], ids=[req], tokens=[[100]], full_payload_token_ranges={req: (first, end)})


@pytest.mark.parametrize("backend", ["python", "rust", "rust_full"])
@pytest.mark.parametrize("scenario", ["preempt", "between_binds", "last_token", "chunked"])
def test_external_only_full_terminal(connector, native, monkeypatch, backend, scenario):
    """Actual RequestHS, attempt change, accumulator, publication and SHM claim."""
    req = producer._request("i1", "e1")
    attempt = store.install_attempt(connector, req_id=req.req_id)
    assert not connector.local_prefix_caching
    if scenario == "preempt":
        spans = [(0, 5), (0, 4), (4, 9)]
    elif scenario == "between_binds":
        spans = [(0, 5), (5, 8), (0, 4), (4, 9)]
    else:
        size = 8 if scenario == "last_token" else 4
        attempt.prompt_len = 8 if scenario == "last_token" else 9
        attempt.rows = RequestHS(attempt.prompt_len, connector.block_size, 1024)
        attempt.rows.restore(store.captures(0, size))
        spans = [(7, 8), (8, 9)] if scenario == "last_token" else [(4, 6), (6, 9), (9, 10)]
    monkeypatch.setenv(_ENV, backend)
    use_native = backend == "rust_full"
    if use_native:
        monkeypatch.setattr(MooncakeOutputRewrite, "_apply_python", _unexpected)
    else:
        monkeypatch.setattr(native, "rewrite_mooncake_captures", _unexpected)
    context = (
        closing(producer._Stage(native, True, stage=0, streaming=False)) if use_native else _pair(True, streaming=False)
    )
    with context as pair:
        if use_native:
            tx = pair.sender
        else:
            tx, rx = pair
            tx._custom_process_func = qwen3_omni.thinker2talker_full_payload
            tx._get_model_config = _model
        tx.register_request(req)
        if scenario == "preempt":
            original = connector.capture_step

            def resume(*args):
                # After the locked callback commits, the same owner can
                # resume before this output is materialized and published.
                merged = original(*args)
                connector.capture_step = original
                _transition(connector, attempt)
                tx.register_request(producer._request("i1", "e1", num_computed_tokens=0))
                return merged

            connector.capture_step = resume
        for first, end in spans:
            out = _step("i1", first, end)
            token = tx.reserve_outputs(out.req_ids)
            row = CaptureRequestContext(0, "i1", connector.current_attempt("i1"), first, attempt.prompt_len)
            finish = MooncakeOutputRewrite(connector, (row,)).finalize(None, snapshots=native if use_native else None)
            late = scenario == "between_binds" and first == 5
            if late:
                # The old D2H is pending when the scheduler retires this attempt.
                retired = store.joint_metadata(
                    omni_retired={"i1"}, omni_cancelled={"i1"}, omni_finished=set(), omni_attempts={}, requests=[]
                )
                assert retired.preempted_req_ids == {"i1"}
                connector.bind_connector_metadata(retired)
                assert connector.current_attempt("i1") is None
            assert finish(out) is out
            if late:
                assert out.sampled_token_ids == [[]] and not out.request_errors
                assert out.pooler_output == out.inter_stage_outputs == [{}]
            adjusted = (first, end) in {(0, 4), (4, 9), (7, 8), (4, 6)}
            assert out.full_payload_prefix_cache_keys == ({"i1": frozenset(KEYS)} if adjusted else None)
            if use_native:
                tx.publish_output(out, token)
            else:
                tx.publish_output(out)
            tx.drain_outputs()
            if late:
                assert connector._delivered_until["i1"] == 5
                connector.bind_connector_metadata(
                    store.joint_metadata(
                        omni_retired=set(),
                        omni_cancelled=set(),
                        omni_finished=set(),
                        omni_attempts={"i1": "next"},
                        requests=[store.capture_meta(attempt)],
                    )
                )
                assert connector.current_attempt("i1") == "next"
                tx.register_request(producer._request("i1", "e1", num_computed_tokens=0))
        tx.request_terminal({"i1"})
        if use_native:
            tx.drain_outputs()
            assert not tx.drain_failures()
            packet = pair.claim(0, "e1")
        else:
            _until(lambda: not tx._pending_save_counts)
            _register(rx)
            _until(lambda: "i1" in rx._full_payload_pending_broadcast_req_ids)
            packet = rx.recv_full_payload_inputs(None)["i1"]
        all_rows = store.captures(0, spans[-1][1])
        torch.testing.assert_close(packet["embed"]["prefill"], all_rows["embedding"])
        torch.testing.assert_close(packet["hidden_states"]["output"], all_rows["hidden"])


@pytest.mark.parametrize("reuse", [False, True])
def test_abort_after_capture_before_publication(native, connector, start, reuse):
    stage = start(stage=0, streaming=False)
    tx = stage.sender
    tx.register_request(producer._request(stream="old"))
    old = store.install_attempt(connector, req_id="r")
    out = _step("r", 0, 5)
    token = tx.reserve_outputs(["r"])
    MooncakeOutputRewrite(connector, (CaptureRequestContext(0, "r", old.token, 0, 9),)).apply(out, snapshots=native)
    _transition(connector, old, finished=True, replacement=reuse)
    tx.abort_requests({"r"})
    if reuse:
        tx.register_request(producer._request(stream="new"))
    tx.publish_output(out, token)
    if reuse:
        fresh = _step("r", 0, 9, offset=300)
        MooncakeOutputRewrite(connector, (CaptureRequestContext(0, "r", "next", 0, 9),)).apply(fresh, snapshots=native)
        producer._publish(tx, fresh)
        tx.request_terminal({"r"})
    tx.drain_outputs()
    stage.claim(0, "old", missing=True)
    if reuse:
        torch.testing.assert_close(stage.claim(0, "new")["embed"]["prefill"], store.captures(0, 9)["embedding"] + 300)
    assert not tx.drain_failures()

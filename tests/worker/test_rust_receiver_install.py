# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Only connector handoff bypasses the Python model's ordinary update path."""

import gc
import uuid
from contextlib import ExitStack
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from tests.worker.test_rust_full import _config, _plane, _runner, _until
from vllm_omni.core.sched.output import OmniChunkRecvHandle
from vllm_omni.worker import rust_full
from vllm_omni.worker.model_states import intermediate_buffer
from vllm_omni.worker.model_states.intermediate_buffer import OmniIntermediateBuffer

pytestmark = [pytest.mark.cpu, pytest.mark.core_model]


@pytest.fixture
def native(monkeypatch):
    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", "rust_full")
    return pytest.importorskip("_omni_shm")


@pytest.fixture
def endpoint(native):
    rx = native.Endpoint(1, "ar", False, {"wakeup_scope": uuid.uuid4().hex}, 4)
    try:
        yield rx
    finally:
        assert rx.close() == "clean"


def _stage(native, rx, data, req="r", stream=None):
    # After the real full-mode handoff, inject model-facing layouts (strided,
    # aliased or device tensors) that cannot be represented in host bytes.
    rx.register(req, stream or req, inline=native.encode_payload({"seed": 1}))
    assert set(rx.full_inputs()) == {req}
    packet = rx.peek(req)
    packet.clear()
    packet.update(data)


def _apply(rx, root, keys=None):
    rx.install_payloads([("r", 0)], {"r": 0}, [root], keys or set())


@pytest.mark.parametrize("streaming", [True, False])
@pytest.mark.parametrize("atomic", [False, True])
def test_real_shm_install_outlives_segment_and_endpoint(native, monkeypatch, streaming, atomic):
    scope = uuid.uuid4().hex
    key = "s_1_0"
    expected = torch.arange(32, dtype=torch.int64).reshape(2, 16)
    with ExitStack() as stack:
        sender = native.ShmBackend(scope, 1, atomic)
        stack.callback(sender.close)
        plane = _plane(_config(2, scope, atomic, streaming), stack)
        rx = plane._endpoint
        runner = _runner(plane)
        runner.model = SimpleNamespace()
        buffer = OmniIntermediateBuffer(1)
        runner.model_state.intermediate_buffer = buffer
        plane.register_receivers([OmniChunkRecvHandle("r", "s")])
        packet = native.encode_payload({"codes": {"audio": expected}, "meta": {"left_context_size": 1}})
        assert sender.publish(2, key, packet)[0] == "published"
        _until(lambda: rx.counters()["received"] == 1)
        if not streaming:
            assert rx.peek("r") is None
            assert plane.recv_full_payload_inputs(None)
        assert sender.claim(key)[0] == "miss"
        signals = plane.get_omni_connector_output()
        assert signals.request_metadata["r"].prompt_token_ids == tuple(range(32))
        address = rx.peek("r")["codes"]["audio"].data_ptr()
        scheduled = SimpleNamespace(num_scheduled_tokens={"r": 32})
        runner.req_states.req_id_to_index.clear()
        runner._sync_native_data_plane_payloads(scheduled)
        assert rx.install_counts()["popped"] == 0 and rx.peek("r") is not None

        def forbidden(*args, **kwargs):
            pytest.fail("connector row used the Python handoff")

        runner.req_states.req_id_to_index["r"] = 0
        with monkeypatch.context() as m:
            m.setattr(plane, "pop_local_stage_payload", forbidden)
            for name in ("update", "_split_gpu_keys", "_store_value"):
                m.setattr(OmniIntermediateBuffer, name, forbidden)
            for name in ("get_tensor_span", "merge_tensor_spans"):
                m.setattr(intermediate_buffer, name, forbidden)
            runner._sync_native_data_plane_payloads(scheduled)
            runner._sync_native_data_plane_payloads(scheduled)
        assert rx.install_counts() == {"batches": 3, "popped": 1, "installed": 1, "spans": 0, "errors": 0}
        assert rx.peek("r") is None
        if streaming:
            assert rx.counters()["authorized"] == 1
            plane.update_pending_generation_recv_hold(["r"], set())
            assert rx.counters()["authorized"] == 2
        plane.abort_requests({"r"})

    gc.collect()
    installed = buffer.buffers[0]
    assert installed["meta"]["left_context_size"] == 1
    assert installed["codes"]["audio"].data_ptr() == address
    assert torch.equal(installed["codes"]["audio"], expected)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_placement_matches_python_and_preserves_aliases(native, endpoint, device):
    if (
        device == "cuda"
        and getattr(torch.accelerator.current_accelerator(check_available=True), "type", None) != "cuda"
    ):
        pytest.skip("needs a CUDA device for resident and nonresident model values")
    value = torch.arange(6.0, device=device, requires_grad=True).reshape(3, 2)
    opaque = {"nested": value}
    packet: dict[Any, Any] = {
        ("embed", "resident"): value,
        "embed": {"new": [value, value.T, opaque]},
        "alias": {"gpu_list": [value, None]},
        "not_dict": {"leaf": value},
        "flat.key": value,
        "top": value,
        ("three", "parts", 3): opaque["nested"],
    }
    keys = {"top", ("embed", "resident"), ("alias", "gpu_list"), ("three", "parts", 3)}
    _stage(native, endpoint, packet)
    for use_native in (False, True):
        buf = OmniIntermediateBuffer(1)
        original: dict[str, Any] = {"keep": 9}
        dest = buf.buffers[0]
        dest.update(embed=original, alias=original, not_dict=0)
        if use_native:
            _apply(endpoint, dest, keys)
        else:
            buf.update(0, packet, keys)
        assert buf.buffers[0] is dest and dest["embed"] is dest["alias"] is original
        assert original["keep"] == 9 and original["new"][2] is opaque
        assert original["new"] is not packet["embed"]["new"] and original["gpu_list"][1] is None
        for tensor in (dest["top"], original["resident"], original["gpu_list"][0], dest["three", "parts", 3]):
            assert not tensor.requires_grad and tensor.device == value.device
            assert tensor.data_ptr() != value.data_ptr() and torch.equal(tensor, value)
        for tensor in (dest["flat.key"], original["new"][0], dest["not_dict"]["leaf"]):
            assert tensor.device.type == "cpu" and not tensor.requires_grad and tensor.is_contiguous()
            assert tensor is not value and torch.equal(tensor, value.cpu())
            if device == "cpu":
                assert tensor.data_ptr() == value.data_ptr()
        transposed = original["new"][1]
        assert transposed.is_contiguous() and torch.equal(transposed, value.T.cpu())
        assert transposed.data_ptr() != value.data_ptr()


def _span(start, end, *, dtype=torch.float32) -> dict[str, Any]:
    return {
        "decode": torch.arange(start, end, dtype=dtype).reshape(-1, 1),
        "decode_token_start": start,
        "decode_token_end": end,
    }


@pytest.mark.parametrize(
    "first,second",
    [
        ((2, 4), (4, 6)),
        ((2, 5), (3, 7)),
        ((2, 5), (3, 4)),
        ((3, 6), (1, 8)),
        ((3, 3), (3, 6)),
        ((3, 6), (6, 6)),
        ((3, 3), (3, 3)),
    ],
)
def test_resident_span_reconciliation(native, endpoint, first, second):
    existing = _span(*first)
    packet = {"embed": {**_span(second[0], second[1], dtype=torch.float64), "extra": 7}}
    packet["embed"]["decode"] += 10
    expected = OmniIntermediateBuffer(1)
    expected.buffers[0]["embed"] = dict(existing)
    expected.update(0, packet)
    row = {"embed": existing}
    _stage(native, endpoint, packet)
    _apply(endpoint, row)
    assert existing is row["embed"]
    ref = expected.buffers[0]["embed"]
    assert (existing["decode_token_start"], existing["decode_token_end"], existing["extra"]) == (
        ref["decode_token_start"],
        ref["decode_token_end"],
        7,
    )
    torch.testing.assert_close(existing["decode"], ref["decode"], rtol=0, atol=0)
    assert endpoint.install_counts()["spans"] == 1


def test_invalid_resident_span_is_replaced(native, endpoint):
    data = {"embed": _span(3, 6)}
    # The model accepts arbitrary Python ints on either side of the span.
    data["embed"].update(decode_token_start=2**65, decode_token_end=2**65 + 3)
    _stage(native, endpoint, data)
    row = {"embed": {**_span(0, 2), "decode_token_end": 9}}
    _apply(endpoint, row)
    assert torch.equal(row["embed"]["decode"], data["embed"]["decode"])
    assert row["embed"]["decode_token_start"] == 2**65
    assert endpoint.install_counts()["spans"] == 1


@pytest.mark.parametrize("failure", ["gap", "invalid", "clone"])
def test_destructive_failure_stops_step_and_preserves_failed_row(native, endpoint, monkeypatch, failure):
    slots = {"a": 2, "b": 0, "c": 1}
    section = {"keep": 3}
    bad = {"early": section, "embed": _span(1, 3)}
    old_tensor = bad["embed"]["decode"]
    buffers = [bad, {}, {}]
    new = {"early": {"partial": 1}, "embed": _span(4, 6) if failure == "gap" else _span(3, 6), "late": torch.ones(1)}
    if failure == "invalid":
        del new["embed"]["decode_token_start"]
    for req in slots:
        _stage(native, endpoint, new if req == "b" else {"installed": req}, req)
    if failure == "clone":

        def broken(*args, **kwargs):
            raise RuntimeError("injected copy failure")

        monkeypatch.setattr(torch.Tensor, "clone", broken)
    with pytest.raises(RuntimeError, match="Non-contiguous|invalid absolute|injected copy"):
        endpoint.install_payloads(list(slots.items()), slots, buffers, {"late"})
    # Deliberate difference: A can leave earlier fields of this row changed.
    # E keeps already committed rows only. Neither retries a popped payload.
    assert buffers[2] == {"installed": "a"} and not buffers[1]
    assert buffers[0] is bad and bad["early"] is section and section == {"keep": 3}
    assert bad["embed"]["decode"] is old_tensor and "late" not in bad
    assert endpoint.peek("a") is endpoint.peek("b") is None and endpoint.peek("c") == {"installed": "c"}
    assert endpoint.install_counts() == {"batches": 1, "popped": 2, "installed": 1, "spans": 0, "errors": 1}


@pytest.mark.parametrize("remove", [False, True], ids=["withdraw", "remove"])
@pytest.mark.parametrize("when", ["snapshot", "before_pop", "after_pop"])
def test_cancel_never_drops_a_scheduled_sibling(native, endpoint, monkeypatch, when, remove):
    slots = {"r": 0, "b": 1, "sibling": 2}
    buffers: list[dict[str, Any]] = [{} for _ in slots]
    first = torch.ones(1)
    _stage(native, endpoint, {"first": first})
    _stage(native, endpoint, {"second": True}, "b")
    _stage(native, endpoint, {"third": True}, "sibling")
    target = "r" if when == "after_pop" else "b"
    epoch = endpoint.epoch(target) if remove else endpoint.activate(target, target)

    def cancel():
        if remove:
            assert endpoint.cancel_receiver(target)
            assert endpoint.epoch(target) is None
        else:
            assert endpoint.cancel(target, epoch)
            assert endpoint.epoch(target) == epoch

    original = torch.Tensor.detach

    def detach(tensor):
        assert tensor is first and endpoint.peek("r") is None
        cancel()
        return original(tensor)

    with monkeypatch.context() as m:
        if when == "snapshot":
            cancel()
        else:
            m.setattr(torch.Tensor, "detach", detach)
        endpoint.install_payloads(list(slots.items()), slots, buffers, set())

    assert torch.equal(buffers[0]["first"], first)
    assert buffers[1] == ({"second": True} if when == "after_pop" else {})
    assert buffers[2] == {"third": True}
    counts = endpoint.install_counts()
    assert counts["popped"] == counts["installed"] == (3 if when == "after_pop" else 2)
    assert counts["errors"] == 0


@pytest.mark.parametrize("action", ["replace", "reuse_then_cancel", "slot", "reenter", "close"])
def test_torch_reentry_cannot_install_a_stale_row(native, endpoint, monkeypatch, action):
    value = torch.ones(1)
    _stage(native, endpoint, {"first": True, "value": value})
    old: dict[str, Any] = {}
    buffers = [old]

    def install():
        endpoint.install_payloads([("r", 0)], {"r": 0}, buffers, set())

    original = torch.Tensor.detach

    def detach(tensor):
        assert endpoint.peek("r") is None
        if action == "replace":
            _stage(native, endpoint, {"new": True}, stream="new")
        elif action == "reuse_then_cancel":
            assert endpoint.cancel_receiver("r")
            _stage(native, endpoint, {"new": True})
            assert endpoint.cancel_receiver("r")
            assert endpoint.epoch("r") is None
        elif action == "close":
            assert endpoint.close() == "clean"
        elif action == "slot":
            buffers[0] = {"next": True}
        else:
            install()
        return original(tensor)

    with monkeypatch.context() as m:
        m.setattr(torch.Tensor, "detach", detach)
        with pytest.raises(RuntimeError, match="reentrant|stale model buffer"):
            install()
    assert old == {} and "first" not in buffers[0]
    assert endpoint.install_counts()["installed"] == 0
    if action == "replace":
        install()
        assert old == {"new": True}


@pytest.mark.parametrize("missing", ["install_payloads", "install_counts"])
def test_install_abi_required_before_any_worker_starts(native, monkeypatch, missing):
    methods = {k: getattr(native.Endpoint, k) for k in ("install_payloads", "install_counts") if k != missing}
    monkeypatch.setattr(native, "Endpoint", type("OldEndpoint", (), methods))
    with pytest.raises(RuntimeError, match="native model buffer installation"):
        rust_full._extension()


def test_streaming_ar_reconciles_unread_and_unacknowledged_spans(native, monkeypatch):
    scope = uuid.uuid4().hex
    with ExitStack() as stack:
        peer = native.ShmBackend(scope, 0, True)
        stack.callback(peer.close)
        plane = _plane(_config(1, scope), stack)
        plane.register_receivers([OmniChunkRecvHandle("r", "s")])
        rx = plane._endpoint

        def send(seq, start, end):
            packet = {"embed": _span(start, end)}
            if not seq:
                packet["ids"] = {"output": [9]}
                packet["extra"] = {"preserved": True}
            assert peer.publish(1, f"s_0_{seq}", native.encode_payload(packet))[0] == "published"
            _until(lambda: rx.counters()["received"] == seq + 1)

        send(0, 1, 4)
        send(1, 3, 6)
        assert rx.peek("r")["embed"]["decode"].shape[0] == 5
        target = {"embed": _span(0, 2)}

        def forbidden(*args, **kwargs):
            pytest.fail("Python reconciled a native connector span")

        monkeypatch.setattr(intermediate_buffer, "get_tensor_span", forbidden)
        monkeypatch.setattr(intermediate_buffer, "merge_tensor_spans", forbidden)
        _apply(rx, target)
        assert rx.peek("r") is None
        send(2, 6, 7)
        next_chunk = rx.peek("r")
        assert next_chunk["extra"]["preserved"] and "output" not in next_chunk["ids"]
        assert next_chunk["embed"]["decode"].shape[0] == 1
        _apply(rx, target)
        assert torch.equal(target["embed"]["decode"], _span(0, 7)["decode"])
        assert rx.install_counts()["spans"] == 2
        plane.abort_requests({"r"})

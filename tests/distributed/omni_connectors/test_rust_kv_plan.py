# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""KV route, binary interoperability and shard assembly against the Python API."""

from __future__ import annotations

import json
import random
import struct
from copy import deepcopy

import pytest
import torch

from vllm_omni.distributed.omni_connectors.kv_transfer_manager import (
    _SAFE_TORCH_DTYPES,
    KVCacheTransferData,
    OmniKVCacheConfig,
    OmniKVTransferManager,
)
from vllm_omni.distributed.omni_connectors.utils import kv_utils as reference

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture
def plan():
    return pytest.importorskip("_omni_shm").KVPlan


def _packet(dtype=torch.float32):
    tensor = torch.arange(24).reshape(2, 4, 3).transpose(0, 1).to(dtype)
    return KVCacheTransferData(
        request_id="sample/音🎤",
        layer_blocks={
            "key_cache": [tensor, None],
            "value_cache": [tensor.flip(0).contiguous() if dtype == torch.float32 else tensor, None],
        },
        block_ids=[2, 1],
        metadata={"seq_len": 4, "custom": {"q": [True, False, None, -7, 1.25], "id": "音🎤"}},
    )


def _same(actual, expected):
    assert actual.keys() == expected.keys()
    for field in ("request_id", "metadata", "block_ids"):
        assert actual[field] == expected[field]
    for cache in ("key_cache", "value_cache"):
        for a, b in zip(actual["layer_blocks"][cache], expected["layer_blocks"][cache], strict=True):
            if b is None:
                assert a is None
            else:
                assert a.shape == b.shape and a.dtype == b.dtype
                assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


@pytest.mark.parametrize(("source", "target"), [(1, 1), (2, 2), (1, 8), (4, 2), (3, 6), (12, 3)])
def test_rank_keys_and_ports_match_both_ends(plan, source, target):
    request = reference.per_sample_kv_request_id("p", 3)
    assert request == plan.sample_id("p", 3)
    for rank in range(max(source, target)):
        topo = reference.KVTPTopology(source, target, rank)
        native = plan(source, target, rank)
        if rank < source:
            assert native.send_keys(request, "0", "1") == reference.build_rank_aware_send_keys(request, "0", "1", topo)
        else:
            with pytest.raises(ValueError):
                native.send_keys(request, "0", "1")
        if rank < target:
            assert native.recv_keys(request, "0", "1") == reference.build_rank_aware_recv_keys(request, "0", "1", topo)
        else:
            with pytest.raises(ValueError):
                native.recv_keys(request, "0", "1")
        assert plan.port(50000, 2, rank, 3) == reference.kv_zmq_port(50000, 2, rank, 3)


def test_bad_topology_or_port_rejected(plan):
    for dims in ((0, 1, 0), (1, 0, 0), (2, 3, 0), (1, 1, 1)):
        with pytest.raises(ValueError):
            plan(*dims)
    with pytest.raises(ValueError):
        plan.port(65535, 1)
    with pytest.raises(ValueError):
        plan.port(1234, 16)
    with pytest.raises(ValueError):
        plan.port(1234, 0, 64, 0)


@pytest.mark.parametrize("dtype", list(_SAFE_TORCH_DTYPES.values()))
def test_exact_bytes_and_bidirectional_interoperability(plan, dtype):
    packet = _packet(dtype)
    expected = packet.to_bytes()
    assert plan.encode(packet) == expected
    assert plan.encode(vars(packet)) == expected
    device = plan.encode_tensor(packet)
    assert device.dtype == torch.uint8 and device.numpy().tobytes() == expected
    decoded = KVCacheTransferData.from_bytes(expected)
    for blob in (expected, memoryview(expected), bytearray(expected), device):
        _same(plan.decode(blob), decoded)
    _same(KVCacheTransferData.from_bytes_device(device), decoded)
    # The raw provider may reuse its storage as soon as decoding returns.
    owned = plan.decode(device)
    device.zero_()
    _same(owned, decoded)


def test_sparse_layers_singleton_stride_and_zero_rows(plan):
    packet = _packet()
    packet.layer_blocks["key_cache"] = [torch.arange(8, dtype=torch.float32)[::2][:1], torch.empty(0, 2, 3)]
    packet.layer_blocks["value_cache"] = [None, None]
    for raw in (plan.encode(packet), plan.encode_tensor(packet)):
        data = plan.decode(raw)
        assert data["layer_blocks"]["value_cache"] == [None, None]
        assert data["layer_blocks"]["key_cache"][0].tolist() == [0]
        assert data["layer_blocks"]["key_cache"][1].shape == (0, 2, 3)


def test_metadata_float_round_trips_exactly(plan):
    packet = _packet()
    rng = random.Random(42)
    packet.metadata["numbers"] = [rng.uniform(0.01, 1234.56) for _ in range(1000)] + [1e-100, 1e100, -0.0]
    for raw in (packet.to_bytes(), plan.encode(packet)):
        assert plan.decode(raw)["metadata"] == packet.metadata


def _rewrite(raw, mutate):
    n = struct.unpack(">I", raw[:4])[0]
    header = json.loads(raw[4 : 4 + n])
    mutate(header)
    body = json.dumps(header, separators=(",", ":")).encode()
    return struct.pack(">I", len(body)) + body + raw[4 + n :]


def test_legacy_index_and_explicit_non_numeric_suffix(plan):
    raw = _packet().to_bytes()
    explicit = _rewrite(raw, lambda h: h["td"][0].update(n="key_cache_extra_suffix"))
    legacy = _rewrite(raw, lambda h: h["td"][0].pop("i"))
    for blob in (explicit, legacy):
        _same(plan.decode(blob), KVCacheTransferData.from_bytes(blob))


@pytest.mark.parametrize(
    "change",
    [
        "short",
        "header",
        "span",
        "overlap",
        "size",
        "dtype",
        "duplicate",
        "count",
        "shape",
        "absent",
        "missing",
        "trailing",
        "name",
        "identity",
    ],
)
def test_rejects_malformed_host_or_packed_tensor(plan, change):
    raw = _packet().to_bytes()

    def mutate(header):
        ds = header["td"]
        if change == "span":
            ds[0]["o"] = -1
        if change == "overlap":
            ds[2]["o"] = 0
        if change == "size":
            ds[0]["b"] -= 1
        if change == "dtype":
            ds[0]["d"] = "cuda"
        if change == "duplicate":
            ds[1]["n"] = "key_cache_0"
        if change == "count":
            header["nl"] = 2**61
        if change == "shape":
            ds[0]["s"] = [2**61, 64]
        if change == "absent":
            ds[1]["x"] = False
        if change == "missing":
            ds.pop()
        if change == "name":
            ds[0]["n"] = "unknown_0"
        if change == "identity":
            header["rid"] = ""

    raw = _rewrite(raw, mutate)
    if change == "short":
        raw = raw[:2]
    if change == "header":
        raw = b"\xff" * 4 + raw[4:]
    if change == "trailing":
        raw += b"x"
    for blob in (raw, torch.tensor(list(raw), dtype=torch.uint8)):
        with pytest.raises(ValueError):
            plan.decode(blob)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_rejects_nonfinite_metadata(plan, value):
    packet = _packet()
    packet.metadata["nested"] = [value]
    with pytest.raises(ValueError, match="finite"):
        plan.encode(packet)


def test_extracts_all_supported_attention_layouts(plan):
    manager = OmniKVTransferManager(OmniKVCacheConfig())
    k = torch.arange(3 * 4 * 2 * 8, dtype=torch.bfloat16).reshape(3, 4, 2, 8)
    v = k + 100
    packed = torch.cat([k, v], dim=-1).transpose(1, 2)
    layers = [(k, v), torch.stack([k, v], dim=0), torch.stack([k, v], dim=1), packed, None]
    args = ("req", [2, 1, 0], 7, layers, 4, "auto", {"extra": [3]})
    expected = manager._extract_kv_cache(*args)
    actual = plan.extract(*args)
    _same(actual, vars(expected))
    assert plan.encode(actual) == expected.to_bytes()
    assert plan.extract("empty", [], 0, layers, 4, "auto") is None
    for ids, bad in (
        ([0, -1, 1], layers),
        ([0, 9, 1], layers),
        ([0, 1], [(k, v[:2])]),
        ([1], layers),
        ([0, 1], [torch.ones(1)]),
    ):
        with pytest.raises(ValueError):
            plan.extract("bad", ids, 7, bad, 4, "auto")


def test_sender_and_receiver_slice_once(plan):
    data = _packet()
    sender = plan(2, 4, 1)
    for target in (2, 3):
        receiver = plan(2, 4, target)
        expected = reference.slice_received_rank_shard(vars(data), reference.KVTPTopology(2, 4, target))
        received = receiver.assemble([vars(data)])
        _same(received, expected)
        sliced = sender.for_target(data, target)
        assert sliced["metadata"]["tp_head_slice"]["source_rank"] == 1
        assert sliced["metadata"]["tp_head_slice"]["side"] == "sender"
        _same(receiver.assemble([plan.decode(plan.encode(sliced))]), sliced)
        with pytest.raises(ValueError, match="target_rank"):
            plan(2, 4, 5 - target).assemble([sliced])
    assert "tp_head_slice" not in data.metadata
    with pytest.raises(ValueError):
        sender.for_target(data, 0)
    with pytest.raises(ValueError, match="divisible"):
        plan(1, 4, 0).for_target(data, 0)


def test_merge_in_source_order_and_reject_partial_or_mismatched(plan):
    receiver = plan(4, 2, 1)
    first = vars(_packet())
    second = deepcopy(first)
    second["layer_blocks"]["key_cache"][0].add_(10)
    both = [first, second]
    _same(receiver.assemble(both), reference.merge_received_rank_shards(both))
    with pytest.raises(ValueError, match="incomplete"):
        receiver.assemble([first])
    with pytest.raises(ValueError, match="mismatched"):
        receiver.assemble([first, dict(second, request_id="wrong")])
    with pytest.raises(ValueError, match="seq_len"):
        receiver.assemble([first, dict(second, metadata={"seq_len": 10})])
    second["layer_blocks"]["value_cache"][0] = None
    with pytest.raises(ValueError, match="partially"):
        receiver.assemble(both)


@pytest.mark.parametrize("number", [2**64 + 1, -(2**63) - 1])
def test_large_json_integer_rejected_on_both_paths(plan, number):
    packet = _packet()
    packet.metadata["nested"] = [{"n": number}]
    with pytest.raises((ValueError, OverflowError)):
        plan.encode(packet)
    raw = packet.to_bytes()
    for blob in (raw, torch.tensor(list(raw), dtype=torch.uint8)):
        with pytest.raises(ValueError, match="integer outside"):
            plan.decode(blob)


def test_json_keeps_integer_limits_quoted_digits_and_integer_enum_key(plan):
    from enum import Enum

    class E(int, Enum):
        A = 1

    packet = _packet()
    packet.metadata["edge"] = {E.A: [2**64 - 1, -(2**63)], "$serde_json::private::Number": 'x"18446744073709551617'}
    raw = packet.to_bytes()
    assert plan.encode(packet) == raw
    _same(plan.decode(raw), KVCacheTransferData.from_bytes(raw))


@pytest.mark.parametrize("fail", [False, True])
def test_copy_stream_fenced_after_last_device_read_even_when_clone_fails(plan, monkeypatch, fail):
    # Route CPU storage through the device-lease path to observe operation
    # ordering without requiring an accelerator. Real streams are tested separately.
    from types import SimpleNamespace

    raw = plan.encode_tensor(_packet())
    original_device = torch.Tensor.device
    original_clone = torch.Tensor.clone
    calls = []

    def device(tensor):
        return torch.device("cuda:0") if tensor is raw else original_device.__get__(tensor)

    def clone(tensor, *args, **kwargs):
        calls.append("clone")
        if fail and len(calls) == 2:
            raise RuntimeError("injected copy failure")
        return original_clone(tensor, *args, **kwargs)

    stream = SimpleNamespace(synchronize=lambda: calls.append("sync"))
    with monkeypatch.context() as m:
        m.setattr(torch.Tensor, "device", property(device))
        m.setattr(torch.Tensor, "clone", clone)
        m.setattr(torch.accelerator, "current_stream", lambda device: stream)
        if fail:
            with pytest.raises(RuntimeError, match="injected copy"):
                plan.decode(raw)
        else:
            plan.decode(raw)
    assert calls == ["clone", "clone", "sync"]


def test_sender_cannot_slice_an_already_partitioned_cache(plan):
    sender, receiver = plan(1, 2, 0), plan(1, 2, 1)
    key = torch.arange(24).reshape(2, 4, 3).float()
    packet = KVCacheTransferData("r", {"key_cache": [key], "value_cache": [key + 1]}, [0], {})
    first = sender.for_target(packet, 0)
    for target in (0, 1):
        with pytest.raises(ValueError, match="reslice"):
            sender.for_target(first, target)
    actual = receiver.assemble([sender.for_target(packet, 1)])
    assert actual["layer_blocks"]["key_cache"][0][0, :, 0].tolist() == [6, 9]
    packet.metadata["tp_head_slice"] = {"applied": True}
    with pytest.raises(ValueError, match="side"):
        receiver.assemble([packet])


@pytest.mark.parametrize(
    "field", ["target_rank", "source_rank", "side", "from_tp", "to_tp", "offset_in_shard", "num_slices"]
)
def test_only_complete_matching_slice_tags_skip_receiver_slicing(plan, field):
    sender, receiver = plan(1, 2, 0), plan(1, 2, 1)
    tagged = sender.for_target(_packet(), 1)
    del tagged["metadata"]["tp_head_slice"][field]
    with pytest.raises(ValueError, match=field):
        receiver.assemble([tagged])
    local = receiver.assemble([_packet()])
    _same(receiver.assemble([local]), local)
    with pytest.raises(ValueError, match="unsliced route"):
        plan(1, 1, 0).assemble([local])

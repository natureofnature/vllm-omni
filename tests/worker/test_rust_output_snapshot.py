# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU differential coverage for the Rust MRv2 snapshot/copy path."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm_omni.model_executor.output_snapshot import NativePackedOutputSnapshot, pack_output_snapshot
from vllm_omni.worker import omni_ar_model_runner as ar

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture(scope="module")
def native():
    module = pytest.importorskip("_omni_shm")
    assert module.SNAPSHOT_API_VERSION == 1
    return module


def _blocked(*args, **kwargs):
    pytest.fail("Python snapshot fallback reached")


def _runner(backend="rust_full"):
    runner = ar.OmniARModelRunner.__new__(ar.OmniARModelRunner)
    runner.model_config = SimpleNamespace(async_chunk=True)
    runner.model = SimpleNamespace()
    runner._omni_data_plane = SimpleNamespace(backend=backend)
    runner._async_mm_snapshot_slots = [{}]
    runner._async_mm_snapshot_events = [None]
    runner._async_mm_snapshot_pending = [False]
    runner._async_mm_snapshot_cursor = 0
    runner._last_multimodal_snapshot_slot = None
    return runner


def test_rust_slot_reuse_on_real_ar_runner(native, monkeypatch):
    runner = _runner()
    waited: list[object] = []
    runner.main_stream = SimpleNamespace(wait_event=waited.append)
    for name in ("_copy_mm_to_snapshot_slot", "pack_output_snapshot", "_has_cuda_tensor", "_async_copy_mm"):
        monkeypatch.setattr(ar, name, _blocked)
    host_outputs = []
    events = []
    for step, length in enumerate([3, 9, 1, 4, 0, 2]):
        source = torch.full((length, 4), step, dtype=torch.bfloat16)
        payload = {
            "hidden_states": {"layers": {0: source, 24: source}},
            "ids": (torch.tensor(step), torch.empty(0, dtype=torch.int64)),
            "meta": {"value": "untouched", "nested": [None, False]},
        }
        result = runner._retain_multimodal_outputs(payload)
        assert isinstance(result, NativePackedOutputSnapshot)
        with pytest.raises(RuntimeError, match="ring exhausted"):
            runner._retain_multimodal_outputs(payload)
        source.fill_(-1)
        sizes = []

        def copy(tensor):
            sizes.append(tensor.numel())
            return tensor.clone()

        host = result.copy_to_cpu(copy)
        assert sizes == [length * 8, 1]
        assert host["meta"] == payload["meta"]
        assert isinstance(host["ids"], tuple)
        host_outputs.append(host)
        events.append(object())
        runner._release_multimodal_snapshot(0, events[-1])
    assert waited == events[:-1]
    assert sorted(t.numel() for t in runner._async_mm_snapshot_slots[0].values()) == [1, 72]
    for step, host in enumerate(host_outputs):
        assert host["ids"][0].item() == step
        layers = host["hidden_states"]["layers"]
        assert torch.all(layers[0] == step)
        layers[0].fill_(-1)
        assert torch.all(layers[24] == step)


@pytest.mark.parametrize("backend", [None, "rust", "python", "python_batch", "rust_batch"])
def test_controls_never_select_snapshot_extension(monkeypatch, backend):
    runner = _runner(backend)
    monkeypatch.setattr(ar, "import_module", _blocked)
    result = runner._retain_multimodal_outputs({"codes": torch.tensor([1])})
    assert type(result) is ar.PackedOutputSnapshot


def test_native_plan_ownership_and_existing_storage(native):
    def pack(values):
        plan = native.SnapshotPlan({"v": values})
        packed = plan.pack({}, 0, reuse_existing_storage=True)
        return packed["v"]

    slab = torch.arange(16, dtype=torch.float32)
    contiguous = [slab[3:7], slab[7:9]]
    same = pack(contiguous)
    assert all(out.data_ptr() == source.data_ptr() for out, source in zip(same, contiguous))
    for noncontiguous in ([slab[3:7], slab[8:]], [slab[7:], slab[2:7]], [slab[::2], slab[1::2]], [slab, slab]):
        copied = pack(noncontiguous)
        torch.testing.assert_close(copied, noncontiguous)
        assert all(out.untyped_storage() is not slab.untyped_storage() for out in copied)


@pytest.mark.parametrize("conjugate", [False, True])
@pytest.mark.parametrize("flag_first", [False, True])
def test_mixed_logical_views_never_borrow_one_slab(native, conjugate, flag_first):
    source = torch.arange(1, 5, dtype=torch.float32)
    if conjugate:
        source = source + 1j * source
    values = [source[:2], source[2:]]
    index = 0 if flag_first else 1
    values[index] = values[index].conj() if conjugate else torch._neg_view(values[index])
    expected = [t.clone() for t in values]
    plan = native.SnapshotPlan({"v": values})
    packed = plan.pack({}, 0, reuse_existing_storage=True)
    assert packed["v"][0].untyped_storage() is not source.untyped_storage()
    torch.testing.assert_close(packed["v"], expected, rtol=0, atol=0)
    torch.testing.assert_close(plan.copy_to_cpu(torch.clone)["v"], expected, rtol=0, atol=0)


def test_native_plan_limits_and_detached_leaves(native):
    values = [torch.tensor(1.0, requires_grad=True), torch.tensor(True), torch.empty(0, dtype=torch.int64)]
    plan = native.SnapshotPlan({"values": values})
    with pytest.raises(RuntimeError, match="not been packed"):
        plan.copy_to_cpu(torch.clone)
    slot: dict[tuple[object, ...], torch.Tensor] = {}
    result = plan.pack(slot, 1)
    assert len(slot) == 1
    assert all(not t.requires_grad for t in result["values"])
    with pytest.raises(RuntimeError, match="already packed"):
        plan.pack(slot, 1)
    with pytest.raises(ValueError, match="changed dtype or size"):
        plan.copy_to_cpu(lambda t: torch.empty(t.numel() + 1, dtype=t.dtype))
    with pytest.raises(ValueError, match="dense"):
        native.SnapshotPlan({"unsupported": torch.tensor([2.0]).to_sparse()})


def test_opaque_metadata_and_empty_mapping(native):
    class Mapping(dict):
        pass

    marker = object()
    value = torch.tensor([1.0])
    plan = native.SnapshotPlan(Mapping(x=value, token=marker))
    view = plan.pack({}, 1)
    host = plan.copy_to_cpu(lambda t: t.cpu())
    value.zero_()
    view["x"].zero_()
    assert host["x"].item() == 1.0 and host["token"] is marker
    with pytest.raises(ValueError, match="unregistered pytree"):
        native.SnapshotPlan({"meta": Mapping(nested=[{"t": value}])})
    empty = native.SnapshotPlan({})
    assert empty.pack({}, 0) == empty.copy_to_cpu(_blocked) == {}


def test_native_client_copy_and_late_finalization(native, caplog):
    value = torch.tensor([[1], [2]])
    payload = {"codes": {"audio": value}, "extra": torch.tensor(7)}
    calls = []

    def finalize(row, *, multimodal_outputs, idx):
        assert multimodal_outputs is payload
        calls.append(idx)
        return {**row, "meta": {"segment_end": bool(idx), "private": idx}}

    inter, client = native.partition_output(
        payload,
        [0, 1, 2],
        [1, 1],
        2,
        2,
        2,
        ["a", "b"],
        "audio",
        async_chunk=True,
        finalize=finalize,
        client_keys=("codes.audio",),
    )
    assert calls == [0, 1]
    assert set(client[0]) == {"meta.segment_end", "codes.audio"}
    assert inter[0]["meta.private"] == 0
    converted = native.client_output([client[0], None, {"bad": ["text"]}], torch.clone)
    converted[0]["codes.audio"].zero_()
    assert inter[0]["codes.audio"].item() == 1
    assert converted[0]["meta.segment_end"].dtype == torch.bool
    assert converted[1:] == [{}, {}]
    assert "bad" in caplog.text


def test_full_rows_isolate_overlaps_but_keep_disjoint_owned_views(native):
    source = torch.arange(9)
    empty = torch.empty(0)
    views = [source[:3], source[2:5], source[6:]]
    rows, _ = native.partition_output(
        {"samples": views, "empty": [empty] * 3},
        [0, 1, 2, 3],
        [1] * 3,
        3,
        3,
        None,
        None,
        "latent",
        async_chunk=False,
        owned=True,
    )
    assert rows[0]["samples"] is views[0] and rows[2]["samples"] is views[2]
    assert rows[1]["samples"].untyped_storage() is not source.untyped_storage()
    assert len({id(r["empty"]) for r in rows}) == 3
    rows[0]["samples"].zero_()
    assert rows[1]["samples"].tolist() == [2, 3, 4]


def test_qwen_native_finalizer_snapshots_live_batch_coordinates(native):
    from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni import Qwen3OmniMoeForConditionalGeneration as Qwen

    batch = SimpleNamespace(num_reqs=2, query_start_loc_np=np.array([0, 2, 3]), num_scheduled_tokens=[2, 1])
    reference = Qwen._frame_finalizer(batch)
    finalize = Qwen._native_frame_finalizer(batch, native)
    assert finalize is not None and reference is not None
    batch.query_start_loc_np[:] = 0
    payload = {
        "codes": {"audio": torch.arange(6).reshape(3, 2)},
        "meta": {"codec_frame_valid": torch.tensor([0, 1, 0]), "first_audio": torch.tensor([0, 1, 1])},
    }
    torch.testing.assert_close(finalize(payload, None).inter_stage, reference(payload, None).inter_stage)
    extra = dict(payload, other=1)
    assert finalize(extra, None) is extra
    batch.num_scheduled_tokens = [0, 1]
    assert Qwen._native_frame_finalizer(batch, native) is None


def test_native_copy_respects_producer_event_and_prepacked_storage(native, monkeypatch):
    packed = pack_output_snapshot({"codes": {"audio": torch.tensor([7]), "ref": torch.tensor([8])}}, {}, max_buckets=2)
    assert packed is not None
    order = []
    stream = object()
    packed.producer_event = SimpleNamespace(wait=lambda s: order.append(s))
    monkeypatch.setattr(ar.PackedOutputSnapshot, "copy_to_cpu", _blocked)
    monkeypatch.setattr(ar, "_async_copy_mm_value", _blocked)

    def copy(tensor, *, copy_stream, pin_memory):
        assert copy_stream is stream and not pin_memory
        order.append(tensor.numel())
        return tensor.clone()

    monkeypatch.setattr(ar, "_async_copy_tensor", copy)
    result = ar._native_copy_mm(native, packed, copy_stream=stream, pin_memory=False)
    assert order == [stream, 2]
    packed["codes"]["audio"].zero_()
    assert result["codes"]["audio"].item() == 7


def test_producer_plan_uses_saved_groups_even_after_mapping_mutation(native, monkeypatch):
    from torch.utils._pytree import tree_flatten

    leaves, spec = tree_flatten({"x": torch.arange(4), "y": torch.arange(3)})
    packed = ar.PackedOutputSnapshot(leaves, spec, [([0], leaves[0]), ([1], leaves[1])])
    expected = packed.copy_to_cpu(torch.clone)
    packed["x"] = torch.empty(13)
    calls = []

    def copy(slab, **kwargs):
        calls.append(slab)
        return slab.clone()

    monkeypatch.setattr(torch, "cat", _blocked)
    monkeypatch.setattr(torch, "empty", _blocked)
    monkeypatch.setattr(ar, "_async_copy_tensor", copy)
    actual = ar._native_copy_mm(native, packed, copy_stream=None, pin_memory=False)
    assert len(calls) == 2 and calls[0] is leaves[0] and calls[1] is leaves[1]
    torch.testing.assert_close(actual, expected)


def test_prepacked_slab_allows_unused_capacity(native):
    from torch.utils._pytree import tree_flatten

    slab = torch.arange(10)
    leaves, spec = tree_flatten({"left": slab[:3], "right": slab[3:5]})
    packed = ar.PackedOutputSnapshot(leaves, spec, [([0, 1], slab)])
    expected = packed.copy_to_cpu(torch.clone)
    result = ar._native_copy_mm(native, packed, copy_stream=None, pin_memory=False)
    torch.testing.assert_close(result, expected)
    assert result["left"].untyped_storage().nbytes() == 5 * slab.element_size()
    with pytest.raises(ValueError, match="slab shorter"):
        native.copy_prepacked_output(leaves, spec, [([0, 1], slab[:4])], torch.clone)


def test_rust_copy_and_merge_raw_outputs(native):
    sr = torch.tensor(22050)
    audio = [torch.arange(3), torch.arange(2)]
    raw = {"sr": [sr, sr], "nested": {"x": (torch.ones(1), None)}, "audio": audio}
    host = native.copy_output_tree(raw, torch.clone)
    assert host["sr"][0] is host["sr"][1] and host["sr"][0] is not sr
    owned = native.copy_output_tree(raw)
    assert owned["audio"][0].untyped_storage() is owned["audio"][1].untyped_storage()
    audio[0].fill_(-1)
    assert owned["audio"][0].tolist() == host["audio"][0].tolist() == [0, 1, 2]
    merged = native.merge_output_trees(owned, {"nested": {"y": 7}})
    assert set(merged["nested"]) == {"x", "y"} and set(owned["nested"]) == {"x"}


@pytest.mark.parametrize("async_chunk", [False, True])
@pytest.mark.parametrize("owned", [False, True])
@pytest.mark.parametrize("padded", [False, True])
def test_differential_dense_partition(native, async_chunk, owned, padded):
    starts = np.array([0, 3, 5])
    scheduled = np.array([3, 2])
    accepted = np.array([2, 1])
    total = 8 if padded else 5
    hidden = torch.arange(total * 3).reshape(total, 3)
    shared = torch.tensor([1, 2])
    outputs = {
        "codes": {"audio": hidden, "ref": [hidden, torch.empty(0)]},
        "hidden_states": {"layers": {0: hidden, 17: hidden + 1}},
        "embed": {"tts_bos": [shared], "tts_pad": [shared]},
        "meta": {"turn_end": [True, False], "step": (hidden, 1)},
        "sr": [torch.tensor(24000), torch.tensor(22050)],
        "extra": [shared, shared],
        "bad": [1],
    }
    kwargs = dict(async_chunk=async_chunk)
    if async_chunk:
        kwargs.update(client_keys=("codes.audio",))
        expected = ar.OmniARModelRunner._build_async_chunk_outputs_from_mm(
            outputs, starts, accepted, 2, 5, total, ["a", "b"], "audio", client_output_keys=("codes.audio",)
        )
    else:
        kwargs.update(owned=owned, hidden=hidden)
        expected = (
            ar.OmniARModelRunner._build_pooler_output_from_cpu(
                hidden, outputs, starts, scheduled, 2, total, accepted, ["a", "b"], "audio", owned
            ),
            None,
        )
    actual = native.partition_output(outputs, starts, accepted, 2, 5, total, ["a", "b"], "audio", **kwargs)
    torch.testing.assert_close(actual, expected)
    assert actual[0][0]["codes.ref"].shape[0] == total
    assert actual[0][0]["codes.audio"].shape[0] == 2
    actual[0][0]["embed.tts_bos"].fill_(99)
    assert actual[0][1]["embed.tts_bos"].tolist() == [1, 2]


@pytest.mark.parametrize(
    "meta",
    [
        {"meta": {"sparse_audio": "1", "req_id": ["b", "x"]}},
        {"meta.sparse_audio": ["TRUE"], "meta": {"req_id": ["b", "a"]}},
        {"meta.sparse_audio": torch.tensor(1), "meta.req_id": ["b", "a"]},
        {"meta.sparse_audio": ["yes"], "meta.req_id": ["b", "b"]},
        {"meta.sparse_audio": "on", "meta.req_id": ["b", "a"], "meta": {"sparse_audio": "off"}},
        {"meta.sparse_audio": "1", "meta.req_id": ["b", "a"], "meta": {"req_id": ["a", "b"]}},
        {"meta.sparse_audio": "1", "meta.req_id": []},
        {"meta.sparse_audio": True, "meta.req_id": ["a", "b"]},
        {"meta.sparse_audio": " 1 ", "meta.req_id": ["a", "b"]},
        {"meta.sparse_audio": [], "meta.req_id": ["a", "b"]},
        {"meta.sparse_audio": ("1",), "meta.req_id": ["a", "b"]},
        {"meta.sparse_audio": b"1", "meta.req_id": ["a", "b"]},
    ],
)
def test_differential_sparse_routing(native, meta):
    outputs = {"audio": [torch.tensor([7]), None], "sr": [torch.tensor(1), torch.tensor(2)], **meta}
    offsets, counts = np.array([0, 1, 2]), np.array([1, 1])
    hidden = torch.ones(2, 4)
    for stream in (False, True):
        if stream:
            expected = ar.OmniARModelRunner._build_async_chunk_outputs_from_mm(
                outputs, offsets, counts, 2, 2, 2, ["a", "b"], "audio"
            )
        else:
            expected = (
                ar.OmniARModelRunner._build_pooler_output_from_cpu(
                    hidden, outputs, offsets, counts, 2, 2, counts, ["a", "b"], "audio"
                ),
                None,
            )
        actual = native.partition_output(
            outputs,
            offsets,
            counts,
            2,
            2,
            2,
            ["a", "b"],
            "audio",
            async_chunk=stream,
            hidden=None if stream else hidden,
        )
        torch.testing.assert_close(actual, expected)

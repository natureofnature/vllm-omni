# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Model-owned row layouts keep their sparse mapping and copy event."""

import uuid
import weakref
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from tests.worker.test_rust_audio_codecs import _configuration, _frame
from tests.worker.test_rust_full import _output, _plane, _request, _runner, _until
from tests.worker.test_rust_output_snapshot import _blocked
from tests.worker.test_rust_output_snapshot import _runner as _ar_runner
from vllm_omni.core.sched.output import OmniChunkRecvHandle
from vllm_omni.model_executor import output_snapshot as model_snapshot
from vllm_omni.model_executor.models.fish_omni.model_state import _FrameRowsSnapshot
from vllm_omni.model_executor.models.ming3_tts.model_state import _LatentRowsSnapshot
from vllm_omni.model_executor.models.moss_tts.local_model_state import _CodeRowsSnapshot
from vllm_omni.worker import omni_ar_model_runner as ar
from vllm_omni.worker import output_snapshot as worker_snapshot

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture
def native(monkeypatch):
    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", "rust_full")
    return pytest.importorskip("_omni_shm")


def _packed(kind, partitioned, device="cpu"):
    flags = torch.tensor([False, True, True, False], device=device)
    if kind in ("moss", "moss_flags"):
        source = torch.arange(16, dtype=torch.int32, device=device).reshape(8, 2).T
        return _CodeRowsSnapshot(source, [2, 0], 4, flags if kind == "moss_flags" else None, partitioned=partitioned)
    if kind in ("fish", "invalid_fish"):
        frames = torch.arange(44, device=device).reshape(4, 11)
        valid = [True, False, True, True] if kind == "fish" else [False] * 4
        return _FrameRowsSnapshot(frames, valid, partitioned=partitioned)
    return _LatentRowsSnapshot(
        torch.arange(120, dtype=torch.float16, device=device).reshape(4, 5, 6),
        flags,
        latent_key="latent.patch",
        flag_key="meta.emitted",
        partitioned=partitioned,
    )


def _assert_equal(actual, expected):
    assert type(actual) is type(expected)
    if isinstance(actual, model_snapshot.RequestOutputSnapshot):
        _assert_equal(actual.inter_stage, expected.inter_stage)
        _assert_equal(actual.client, expected.client)
    elif isinstance(actual, dict):
        assert actual.keys() == expected.keys()
        for key in actual:
            _assert_equal(actual[key], expected[key])
    elif isinstance(actual, list):
        for x, y in zip(actual, expected, strict=True):
            _assert_equal(x, y)
    elif isinstance(actual, (torch.Tensor, np.ndarray)):
        assert actual.dtype == expected.dtype and actual.shape == expected.shape
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    else:
        assert actual == expected


@pytest.mark.parametrize("kind", ["moss", "moss_flags", "fish", "invalid_fish", "ming"])
@pytest.mark.parametrize("partitioned", [False, True])
def test_sparse_rows_differential_and_host_ownership(native, monkeypatch, kind, partitioned):
    assert model_snapshot.PackedOutputSnapshot is worker_snapshot.PackedOutputSnapshot
    assert model_snapshot.RequestOutputSnapshot is worker_snapshot.RequestOutputSnapshot
    runner = _ar_runner()
    runner.model_config.async_chunk = partitioned
    packed = _packed(kind, partitioned)
    expected = packed.copy_to_cpu(torch.clone)
    monkeypatch.setattr(type(packed), "copy_to_cpu", _blocked)
    monkeypatch.setattr(ar, "_async_copy_mm", _blocked)
    monkeypatch.setattr(ar, "_async_copy_mm_value", _blocked)
    monkeypatch.setattr(ar, "_copy_mm_to_snapshot_slot", _blocked)
    assert runner._retain_multimodal_outputs(packed) is packed
    assert not any(runner._async_mm_snapshot_pending)
    # The model may record an event *after* the runner captured the object.
    stream = MagicMock()
    packed.producer_event = MagicMock()
    seen = []

    def copy(value, **kwargs):
        packed.producer_event.wait.assert_called_once_with(stream)
        seen.append(value)
        return value.detach()  # a CPU alias, even for a noncontiguous view

    with monkeypatch.context() as patch:
        patch.setattr(ar, "_async_copy_tensor", copy)
        # Copy builds views. Value reads would be unsafe before D2H completes.
        for key in ("item", "tolist", "__bool__", "__int__"):
            patch.setattr(torch.Tensor, key, _blocked)
        actual = ar._native_copy_mm(native, packed, copy_stream=stream, pin_memory=False)
    assert len(seen) == (2 if kind in ("moss_flags", "ming") else 1)
    for tensor in seen:
        tensor.fill_(0)
    for _ in range(3):
        ar._native_copy_mm(native, packed, copy_stream=stream, pin_memory=False)
    _assert_equal(actual, expected)


@pytest.mark.parametrize("partitioned", [False, True])
def test_no_decode_rows(native, partitioned):
    # With zero gathered rows the unpartitioned Python split(1) yields a
    # spurious row. The model normally bypasses that step; keep all requests empty.
    packed = _CodeRowsSnapshot(torch.empty(0, 8, dtype=torch.int32), [], 3, partitioned=partitioned)
    actual = native.copy_row_snapshot(packed, torch.clone)
    if partitioned:
        _assert_equal(actual, packed.copy_to_cpu(torch.clone))
    else:
        _assert_equal(actual, {"codes": {"audio": [torch.empty(0, 8, dtype=torch.int32)] * 3}})


@pytest.mark.parametrize(
    "kind,attr,value",
    [
        ("moss", "_decode_rows", [0, 0]),
        ("moss", "_decode_rows", [-1, 2]),
        ("moss", "_decode_rows", [0, 4]),
        ("moss", "_decode_rows", [0, torch.tensor(1)]),
        ("moss", "_decode_rows", [0]),
        ("moss_flags", "_first_audio", torch.ones(4, 1)),
        ("moss_flags", "_first_audio", torch.ones(3)),
        ("fish", "_valid", [False] * 3),
        ("fish", "_valid", [torch.tensor(True)] * 4),
        ("ming", "_emitted", torch.zeros(3)),
        ("ming", "_keys", ("key", "key")),
    ],
)
def test_invalid_row_maps_fail_before_copy(native, kind, attr, value):
    packed = _packed(kind, True)
    setattr(packed, attr, value)
    with pytest.raises((TypeError, ValueError)):
        native.copy_row_snapshot(packed, _blocked)


def test_unsupported_subclass_and_generic_dict_helpers(native):
    class Unsupported(_CodeRowsSnapshot):
        def copy_to_cpu(self, copy_tensor):
            return {"other": []}

    runner = _ar_runner()
    runner.model.mm_outputs_fresh_per_step = True
    bad = Unsupported(torch.zeros(1, 8), [0], 1)
    with pytest.raises(TypeError, match="unsupported rust_full packed snapshot"):
        runner._retain_multimodal_outputs(bad)
    assert not any(runner._async_mm_snapshot_pending)
    assert not runner._async_mm_snapshot_slots[0]
    with pytest.raises(TypeError, match="unsupported rust_full packed snapshot"):
        native.copy_row_snapshot(bad, _blocked)
    packed = _packed("moss", True)
    for operation in (
        lambda: native.SnapshotPlan(packed),
        lambda: native.copy_output_tree(packed),
        lambda: native.merge_output_trees(packed, {}),
        lambda: native.merge_output_trees({}, packed),
        lambda: native.partition_output(
            packed, np.arange(5), np.ones(4, dtype=int), 4, 4, 4, list("abcd"), "latent", async_chunk=True
        ),
    ):
        with pytest.raises(TypeError, match="packed snapshot"):
            operation()


def _submit(native, packed, n, *, streams=None, partitioned=True, **kwargs):
    output = _output(7)
    output.req_ids = ["r", *[f"r{i}" for i in range(1, n)]]
    output.pooler_output = output.inter_stage_outputs = None
    main, copy, event = streams or (MagicMock(), MagicMock(), MagicMock())
    return ar.OmniAsyncOutput(
        model_runner_output=output,
        sampler_output=SimpleNamespace(
            sampled_token_ids=torch.full((n, 1), 7),
            sampling_mask_tensors=None,
            logprobs_tensors=None,
            num_nans=None,
        ),
        num_sampled_tokens=torch.ones(n, dtype=torch.int32),
        main_stream=main,
        copy_stream=copy,
        copy_event=event,
        input_batch=SimpleNamespace(query_start_loc_np=np.arange(n + 1), num_scheduled_tokens=[1] * n, num_reqs=n),
        async_chunk=partitioned,
        engine_output_type="latent",
        multimodal_outputs=packed,
        native_snapshots=native,
        **kwargs,
    )


@pytest.mark.parametrize("kind", ["moss_flags", "fish", "ming"])
@pytest.mark.parametrize("partitioned", [False, True])
def test_actual_runner_keeps_producer_until_copy_finishes(native, monkeypatch, kind, partitioned):
    monkeypatch.setattr(torch.accelerator, "set_stream", lambda _: None)
    packed = _packed(kind, partitioned)
    ref = weakref.ref(packed)
    expected = _submit(None, packed, 4, partitioned=partitioned).get_output()
    monkeypatch.setattr(type(packed), "copy_to_cpu", _blocked)
    monkeypatch.setattr(ar, "_async_copy_mm_value", _blocked)
    pending = _submit(native, packed, 4, partitioned=partitioned)
    del packed
    assert ref() is not None
    pending.copy_event.synchronize.side_effect = lambda: ref() or pytest.fail("released before copy event")
    output = pending.get_output()
    pending.copy_event.synchronize.assert_called_once_with()
    assert ref() is None
    _assert_equal(output.inter_stage_outputs, expected.inter_stage_outputs)
    _assert_equal(output.pooler_output, expected.pooler_output)
    _assert_equal(output.multimodal_outputs, expected.multimodal_outputs)


def test_incompatible_row_finalizers_rejected_before_copy(native):
    for opts in (
        {"finalize_multimodal": _blocked},
        {"finalize_pooler_payload": _blocked},
        {"partitioned": False},
        {"extra_multimodal_outputs": ({"z": 1}, MagicMock())},
        {"streaming_audio": MagicMock()},
    ):
        with pytest.raises(ValueError, match="Partitioned row"):
            _submit(native, _packed("fish", True), 4, **opts)


@pytest.mark.parametrize("profile", ["fish_omni", "ming_tts"])
def test_model_rows_through_materializer_and_shm(native, monkeypatch, profile):
    monkeypatch.setattr(torch.accelerator, "set_stream", lambda _: None)
    monkeypatch.setattr(_FrameRowsSnapshot, "copy_to_cpu", _blocked)
    monkeypatch.setattr(_LatentRowsSnapshot, "copy_to_cpu", _blocked)
    monkeypatch.setattr(ar, "_async_copy_mm", _blocked)
    monkeypatch.setattr(ar, "_async_copy_mm_value", _blocked)
    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_TRIPWIRES", "1")
    scope = uuid.uuid4().hex
    if profile == "fish_omni":
        settings = {"codec_chunk_frames": 4, "initial_codec_chunk_frames": 3}
        source = _frame(profile, 7)
        packed = _FrameRowsSnapshot(source, [True], partitioned=True)
    else:
        # Test the paired layout with the two-stage Ming policy's keys.
        # Ming3's default single-stage PCM output has no connector edge.
        settings = {"latent_chunk_size": 4, "initial_latent_chunk_size": 2}
        source = torch.arange(6, dtype=torch.float32).reshape(1, 2, 3)
        packed = _LatentRowsSnapshot(
            source, torch.tensor([True]), latent_key="ming_latent_patch", flag_key="ming_has_patch", partitioned=True
        )
    with ExitStack() as stack:
        tx, rx = (_plane(_configuration(profile, i, True, settings, scope=scope), stack) for i in (0, 1))
        rx.register_receivers([OmniChunkRecvHandle("r", "s")])
        tx.register_request(_request())
        runner = _runner(tx)
        pending = _submit(native, packed, 1)
        source.fill_(-1)
        runner._reserve_native_data_plane_outputs(pending.model_runner_output)
        job = runner._materialize_native_output(pending)
        stack.callback(runner._native_output_materializer.close)
        assert job.get_output() is pending.model_runner_output
        tx.request_terminal({"r"})
        tx.drain_outputs()
        assert not tx.get_omni_connector_output().permanent_send_failures
        _until(lambda: rx.coverage()["endpoint"]["received"] == 1)
        assert not rx.get_omni_connector_output().permanent_recv_failures
        payload = rx.pop_local_stage_payload("r")
        if profile == "fish_omni":
            assert payload["codes"]["audio"].flatten().tolist() == list(range(7, 17))
        else:
            assert payload["codes"]["audio"].tolist() == [0]
            torch.testing.assert_close(payload["latent"], torch.arange(6, dtype=torch.float32).reshape(1, 2, 3))
        assert payload["meta"]["finished"]
        assert not any(tx.coverage()["tripwires"]["counts"].values())
        assert not any(rx.coverage()["tripwires"]["counts"].values())
        rx.abort_requests({"r"})


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA producer and copy stream")
@pytest.mark.parametrize("kind", ["moss_flags", "fish", "ming"])
def test_cuda_late_producer_and_host_rows_survive_allocator_reuse(native, monkeypatch, kind):
    monkeypatch.setattr(ar, "PIN_MEMORY", True)
    expected = _packed(kind, True).copy_to_cpu(torch.clone)
    runner = _ar_runner()
    packed = runner._retain_multimodal_outputs(_packed(kind, True, "cuda"))
    source = next(getattr(packed, name) for name in ("_codes", "_frames", "_latent") if hasattr(packed, name))
    final = source.clone()
    source.zero_()
    main, producer, copy = torch.cuda.current_stream(), torch.cuda.Stream(), torch.cuda.Stream()
    producer.wait_stream(main)
    with torch.cuda.stream(producer):
        torch.cuda._sleep(10_000_000)
        source.copy_(final)
        final.record_stream(producer)
        packed.record_producer_event(producer)
    ref = weakref.ref(packed)
    pending = _submit(native, packed, 4, streams=(main, copy, torch.cuda.Event()))
    del packed, source, final
    assert ref() is not None
    for _ in range(16):
        _packed(kind, True, "cuda")
    first = pending.get_output().inter_stage_outputs
    assert ref() is None
    _assert_equal(first, expected.inter_stage)
    for _ in range(4):
        _submit(native, _packed(kind, True, "cuda"), 4, streams=(main, copy, torch.cuda.Event())).get_output()
    _assert_equal(first, expected.inter_stage)


@pytest.mark.parametrize("kind", ["moss_flags", "fish", "ming"])
@pytest.mark.parametrize("partitioned", [False, True])
def test_runner_batch_size_must_match_before_field_copy(native, monkeypatch, kind, partitioned):
    monkeypatch.setattr(torch.accelerator, "set_stream", lambda _: None)
    monkeypatch.setattr(ar, "_async_copy_tensor", _blocked)
    with pytest.raises(ValueError, match="request batch"):
        _submit(native, _packed(kind, partitioned), 3, partitioned=partitioned)


@pytest.mark.parametrize("partitioned", [False, True])
def test_numpy_rewrap_overlapping_cpu_storage(native, partitioned):
    frames = torch.arange(44).reshape(4, 11)[1:]
    packed = _FrameRowsSnapshot(frames, [True] * 3, partitioned=partitioned)
    expected = packed.copy_to_cpu(torch.clone)

    def rewrap(value):
        wrapped = torch.as_tensor(value.numpy())
        assert wrapped.untyped_storage().data_ptr() != value.untyped_storage().data_ptr()
        assert wrapped.data_ptr() == value.data_ptr()
        return wrapped

    actual = native.copy_row_snapshot(packed, rewrap)
    frames.add_(10)
    _assert_equal(actual, expected)


def test_real_moss_local_flags_prefix_cache_and_completed_output_callback(native, monkeypatch):
    from vllm_omni.core.prefix_cache import stage_prefix_cache_config
    from vllm_omni.model_executor.models.moss_tts.first_audio_state import MossEarlyFirstAudioState
    from vllm_omni.model_executor.models.moss_tts.modeling_moss_tts_talker import MossTTSLocalTalkerForGeneration
    from vllm_omni.worker.prefix_cache import MRv2PrefixCacheMixin

    monkeypatch.setattr(torch.accelerator, "set_stream", lambda _: None)
    runner = _ar_runner()
    runner._snapshot_prefix_cache_model_policy(object.__new__(MossTTSLocalTalkerForGeneration))
    assert runner._omni_cache_policy.native_kv_cache_only
    assert (
        stage_prefix_cache_config(
            kv_cache_config=None,
            cache_config=SimpleNamespace(enable_prefix_caching=True),
            kv_transfer_config=None,
            scheduler_config=None,
            model_config=runner.model_config,
            is_pooling_model=False,
            model_cache_policy=runner._omni_cache_policy,
        )
        is None
    )
    early = MossEarlyFirstAudioState(SimpleNamespace(model=SimpleNamespace(audio_pad_token_id=1024)), None)
    monkeypatch.setattr(early, "_publish", lambda ids, codes, valid: ids)
    early.waiting.update(["a", "b"])
    codes = torch.tensor([[1, 2], [1024, 1024]])
    early.after_mtp(["a", "b"], codes)
    flags = early.take_flags(["a", "b"], codes.device)
    assert flags.shape == (2,) and flags.tolist() == [True, False]
    packed = _CodeRowsSnapshot(codes, [0, 1], 2, flags, partitioned=True)
    seen = []

    def finalize(output):
        seen.append(output.inter_stage_outputs)
        return output

    finalizer = MRv2PrefixCacheMixin._prefix_cache_output_finalizer(None, finalize, mergeable=True)
    output = _submit(native, packed, 2, finalize_output=finalizer).get_output()
    assert len(seen) == 1 and seen[0] is output.inter_stage_outputs
    _assert_equal(seen[0], packed.copy_to_cpu(torch.clone).inter_stage)

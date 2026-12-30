# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MRv2 prefix overlays at materialization, through native publication."""

from types import SimpleNamespace
from uuid import uuid4

import pytest
import torch

from tests.worker import test_mooncake_capture as moon
from tests.worker import test_omni_ar_model_runner as ar
from tests.worker import test_rust_producer as producer
from tests.worker.test_rust_full import _config
from tests.worker.test_rust_qwen3_policy import _rows
from vllm_omni.core.prefix_cache.interface import StageCacheOutputs
from vllm_omni.worker import prefix_cache as prefix
from vllm_omni.worker import rust_full

two_request_ar_runner = ar.two_request_ar_runner
start = producer.start
pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture
def native():
    return pytest.importorskip("_omni_shm")


def _delta(native, before):
    return {key: value - before[key] for key, value in native.prefix_overlay_counts().items()}


def _rewrite(outputs, rows=((0, "a"),)):
    def materialize(step_id, req_ids, *, include_uncached):
        assert step_id == 7 and req_ids == [req for _, req in rows] and not include_uncached
        return outputs

    return prefix.PrefixCacheRewrite(SimpleNamespace(materialize=materialize), 7, rows)


@pytest.mark.parametrize("alias", ["channel", "payload", "independent"])
def test_overlay_matches_reference_without_copying_payloads(native, alias):
    before = native.prefix_overlay_counts()
    cached = StageCacheOutputs({"a": object(), "c": object()}, {"audio": {"a": object()}, "not_published": {}})
    rows = ((0, "a"), (2, "c"))
    stamps = {"a": frozenset({"prior"}), "b": frozenset({"unaffected"})}
    results = []
    for backend in (None, native):
        a = {"hidden": 1, "audio": 2, "raw": 3}
        miss = {"audio": 4}
        batch = [a, miss, None]
        pooler = batch if alias == "channel" else [a if alias == "payload" else dict(a)]
        client = [{"audio": 0}, {}, {"hidden": 5}]
        output = SimpleNamespace(
            req_ids=["a", "b", "c"],
            inter_stage_outputs=batch,
            pooler_output=pooler,
            multimodal_outputs=client,
            full_payload_prefix_cache_keys=stamps,
        )
        original = pooler[0]
        _rewrite(cached, rows).apply(output, snapshots=backend)
        assert output.inter_stage_outputs is batch and output.pooler_output is pooler
        assert output.multimodal_outputs is client and pooler[0] is original and batch[0] is a
        assert batch[1] is miss and miss == {"audio": 4}
        assert (
            a == pooler[0] == {"hidden": cached.hidden_states["a"], "audio": cached.mm_outputs["audio"]["a"], "raw": 3}
        )
        assert client == [{"audio": a["audio"]}, {}, {"hidden": cached.hidden_states["c"]}]
        assert output.full_payload_prefix_cache_keys == {
            "a": frozenset({"prior", "hidden", "audio"}),
            "b": frozenset({"unaffected"}),
            "c": frozenset({"hidden"}),
        }
        assert all(type(keys) is frozenset for keys in output.full_payload_prefix_cache_keys.values())
        assert stamps["a"] == frozenset({"prior"})
        results.append(vars(output))
    assert results[0] == results[1]
    assert _delta(native, before) == dict(
        calls=1, rows=2, replaced_rows=2, replaced_fields=6 if alias == "independent" else 4, errors=0
    )


def test_no_replacements_preserve_stamp_identity(native):
    before = native.prefix_overlay_counts()
    output = moon._output()
    # Untouched metadata is free to alias across requests.
    output.multimodal_outputs = [{"raw": 42}] * 2
    original = output.full_payload_prefix_cache_keys = {"b": frozenset({"old"})}
    _rewrite(StageCacheOutputs(None, {"absent": {}})).apply(output, snapshots=native)
    assert output.full_payload_prefix_cache_keys is original
    assert _delta(native, before) == dict(calls=1, rows=1, replaced_rows=0, replaced_fields=0, errors=0)


@pytest.mark.parametrize("fault", ["missing", "stamp", "shape", "mismatch", "absent_ids", "cross_row", "miss_alias"])
def test_invalid_late_row_cannot_partially_commit_or_consume_again(native, fault):
    before = native.prefix_overlay_counts()
    output = moon._output(aliased=False)
    original = output.full_payload_prefix_cache_keys = {"a": frozenset({"prior"})}
    keys = {"a": _rows(6), "b": _rows(2)}
    rows: tuple[tuple[int, str], ...] = ((0, "a"), (1, "b"))
    if fault == "missing":
        del keys["b"]
    elif fault == "stamp":
        original["b"] = "not a key set"
    elif fault == "shape":
        output.multimodal_outputs[1] = ["bad payload"]
    elif fault == "mismatch":
        output.req_ids.reverse()
    elif fault == "absent_ids":
        del output.req_ids
    else:
        output.multimodal_outputs[1] = output.inter_stage_outputs[0]
        if fault == "miss_alias":
            rows = rows[:1]
    first = output.inter_stage_outputs[0]["hidden_states.layer_0"]
    rewrite = _rewrite(StageCacheOutputs(None, {"hidden_states.layer_0": keys}), rows)
    with pytest.raises(AttributeError if fault == "absent_ids" else (KeyError, TypeError, ValueError)):
        rewrite.apply(output, snapshots=native)
    assert output.full_payload_prefix_cache_keys is original
    assert original["a"] == frozenset({"prior"})
    assert output.inter_stage_outputs[0]["hidden_states.layer_0"] is first
    for consume in (rewrite.discard, lambda: rewrite.apply(output, snapshots=native)):
        with pytest.raises(RuntimeError, match="already consumed"):
            consume()
    assert _delta(native, before) == dict(calls=1, rows=len(rows), replaced_rows=0, replaced_fields=0, errors=1)


def test_stamp_error_precedes_any_dictionary_mutation(native):
    class ReadOnly(SimpleNamespace):
        @property
        def full_payload_prefix_cache_keys(self):
            return {"a": ("other",)}

    output = ReadOnly(req_ids=["a"], inter_stage_outputs=[{"hidden": 4}], pooler_output=None, multimodal_outputs=None)
    with pytest.raises(AttributeError):
        native.overlay_cached_rows(output, ((0, "a"),), {"a": 5}, {})
    assert output.inter_stage_outputs == [{"hidden": 4}]


def test_unmergeable_discard_consumes_once_without_native_call(native):
    before = native.prefix_overlay_counts()
    discarded: list[int] = []
    rewrite = prefix.PrefixCacheRewrite(SimpleNamespace(discard_step=discarded.append), 8, ((0, "a"),))
    with pytest.raises(prefix.OmniPrefixCacheUnmatchError):
        prefix.MRv2PrefixCacheMixin._prefix_cache_output_finalizer(rewrite, None, mergeable=False, snapshots=native)
    with pytest.raises(RuntimeError, match="already consumed"):
        rewrite.apply(moon._output(), snapshots=native)
    assert discarded == [8]
    assert native.prefix_overlay_counts() == before


@pytest.mark.parametrize("mode", ["thinker", "full"])
def test_actual_qwen_sampler_uses_only_native_overlay(native, monkeypatch, two_request_ar_runner, mode):
    runner = two_request_ar_runner
    merged = torch.full((14, 2), 42, dtype=torch.bfloat16)
    rewrite = _rewrite(StageCacheOutputs(None, {"hidden_states.layer_24": {"a": merged}}))
    runner._prefix_cache_save_mrv2 = lambda *args: rewrite
    monkeypatch.setattr(prefix, "_overlay_cached_rows", lambda *args: pytest.fail("Python overlay in rust_full"))
    before = native.prefix_overlay_counts()
    written = []
    overlay = native.overlay_cached_rows

    def observe(output, *args):
        overlay(output, *args)
        assert output.inter_stage_outputs[0]["hidden_states.layer_24"] is merged
        assert output.full_payload_prefix_cache_keys == {"a": frozenset({"hidden_states.layer_24"})}
        if mode == "full":
            assert output.multimodal_outputs[0]["hidden_states.layer_24"] is merged
        written.append(output)

    monkeypatch.setattr(native, "overlay_cached_rows", observe)
    ar._exercise_native_qwen_snapshot(runner, monkeypatch, mode, gpu=False)
    assert len(written) == 1
    assert _delta(native, before) == dict(
        calls=1, rows=1, replaced_rows=1, replaced_fields=2 if mode == "full" else 1, errors=0
    )


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_reference_runners_never_call_native_overlay(native, monkeypatch, two_request_ar_runner, backend):
    runner = two_request_ar_runner
    runner._omni_data_plane = SimpleNamespace(backend=backend)
    runner.sampler = object()
    runner._materialize_native_output = lambda output: output
    value = _rows(6)
    rewrite = _rewrite(StageCacheOutputs(None, {"hidden_states.layer_0": {"a": value}}))
    runner._prefix_cache_save_mrv2 = lambda *args: rewrite
    monkeypatch.setattr(native, "overlay_cached_rows", lambda *args: pytest.fail("unexpected native overlay"))
    runner.sample_tokens(None)
    finalize = ar.omni_ar_model_runner.OmniAsyncOutput.call_args.kwargs["finalize_output"]
    output = finalize(moon._output())
    assert output.inter_stage_outputs[0]["hidden_states.layer_0"] is value


@pytest.mark.parametrize(
    "name,value",
    [
        ("PREFIX_OVERLAY_API_VERSION", True),
        ("PREFIX_OVERLAY_API_VERSION", 0),
        ("overlay_cached_rows", None),
        ("prefix_overlay_counts", None),
    ],
)
def test_missing_native_overlay_refused_at_startup(native, monkeypatch, name, value):
    monkeypatch.setattr(native, name, value)
    config = _config(0, uuid4().hex)
    with pytest.raises(RuntimeError, match="Incompatible rust_full extension .*prefix|missing=.*overlay"):
        rust_full.RustFullDataPlane(config, config.model_config)


@pytest.mark.parametrize("cancelled", [False, True])
def test_mooncake_then_prefix_then_publish(native, cancelled):
    connector = moon.CaptureConnector()
    external = moon.MooncakeOutputRewrite(connector, (moon.CaptureRequestContext(0, "a", "attempt-a", 4, 6),))
    if cancelled:
        connector.attempts["a"] = "new"
    merged = _rows(6)
    local = _rewrite(StageCacheOutputs(None, {"hidden_states.layer_0": {"a": merged}}))
    output = moon._output()

    def publish(out):
        assert connector.calls == [("a", "attempt-a", 4, 6)]
        if cancelled:
            assert out.sampled_token_ids[0] == [] and out.inter_stage_outputs[0] == {}
            assert out.full_payload_prefix_cache_keys is None
        else:
            for rows in (out.inter_stage_outputs, out.pooler_output, out.multimodal_outputs):
                assert rows[0]["hidden_states.layer_0"] is merged
                assert rows[0]["hidden_states.layer_24"].shape == (6, 2)
            assert out.full_payload_prefix_cache_keys == {
                "a": frozenset({"hidden_states.layer_0", "hidden_states.layer_24"})
            }
        return out

    finish = prefix.MRv2PrefixCacheMixin._prefix_cache_output_finalizer(
        local, publish, mergeable=True, snapshots=native
    )
    assert external.finalize(finish, snapshots=native, prefix=local)(output) is output
    with pytest.raises(RuntimeError, match="already consumed"):
        local.discard()


@pytest.mark.parametrize("count,misaligned", [(6, False), (2, False), (6, True)])
def test_full_accumulator_receives_only_the_cached_key_stamp(native, start, count, misaligned):
    stage = start(stage=0, streaming=False)
    sender = stage.sender
    sender.register_request(producer._request())
    for begin, end in ((0, 4), (0, 2), (2, 6)):
        if end == 2:
            sender.register_request(producer._request(num_computed_tokens=0))
        payload = {
            "hidden_states.layer_0": _rows(end - begin),
            "hidden_states.layer_24": _rows(end - begin, 40 + begin),
            **{f"embed.tts_{name}": _rows(1) for name in ("bos", "pad", "eos")},
        }
        output = producer._output([payload], tokens=[[100]], full_payload_token_ranges={"r": (begin, end)})
        if begin == 2:
            if misaligned:
                payload["hidden_states.layer_24"] = _rows(3)
            merged = _rows(count, 70)
            rewrite = _rewrite(StageCacheOutputs(None, {"hidden_states.layer_0": {"r": merged}}), ((0, "r"),))
            rewrite.apply(output, snapshots=native)
        producer._publish(sender, output)
    sender.request_terminal({"r"})
    sender.drain_outputs()
    if misaligned:
        assert "do not align" in sender.drain_failures()["r"][1]
        stage.claim(0, missing=True)
        return
    assert not sender.drain_failures()
    packet = stage.claim(0)
    torch.testing.assert_close(packet["embed"]["prefill"], torch.cat([_rows(4), _rows(count, 70)[-2:]]))
    torch.testing.assert_close(packet["hidden_states"]["output"], torch.cat([_rows(4, 40), _rows(4, 42)[2:]]))


def test_abort_and_reuse_while_cached_output_is_pending(native, start):
    stage = start()
    sender = stage.sender
    sender.register_request(producer._request())
    old = sender.reserve_outputs(["r"])
    sender.abort_requests({"r"})
    sender.register_request(producer._request(stream="new"))
    fresh = sender.reserve_outputs(["r"])
    for ticket, value in ((old, 1), (fresh, 2)):
        output = producer._output([producer._frame(0)])
        cached = StageCacheOutputs(None, {"codes.audio": {"r": producer._frame(value)["codes.audio"]}})
        _rewrite(cached, ((0, "r"),)).apply(output, snapshots=native)
        sender.publish_output(output, ticket)
    sender.drain_outputs()
    stage.claim(0, missing=True)
    assert stage.claim(0, "new")["codes"]["audio"].tolist() == [2, 12]
    assert not sender.drain_failures()

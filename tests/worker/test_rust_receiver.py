# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Native receive policy at the runtime claim / scheduler handoff boundaries."""

import threading

import numpy as np
import pytest
import torch

from vllm_omni.outputs import SchedulingMetadataUpdate
from vllm_omni.worker.omni_data_plane import OmniRunnerDataPlane

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture
def receiver():
    return pytest.importorskip("_omni_shm").Receiver


def _claim(rx, seq, *, req="r", stream="s", stage=1, index=None):
    key = f"{stream}_{stage - 1}_{seq if index is None else index}"
    assert rx.credit(req)[:2] == (stream, key)
    op = (37, seq + 1)
    assert not rx.bind(req, op, "accepted")
    assert rx.credit(req) is None
    assert rx.accepts(op, stream, key)
    return op, stream, key


def _assert_empty(rx):
    assert not rx.has_output()
    assert rx.drain() == (set(), set(), {}, set(), {})


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("error", [None, "consumed_error"])
@pytest.mark.parametrize("replace", [False, True])
def test_register_during_unlocked_decode(receiver, streaming, error, replace):
    rx = receiver(1, streaming, "ar", False, False)
    rx.register("r", "s", client=3, deadline=42.0)
    assert rx.credit("r") == ("s", "s_0_0", None if streaming else 42.0)
    event = _claim(rx, 0)
    # A scheduler replay can allocate a new handle for the same wire stream.
    assert rx.register("r", "fresh" if replace else "s", client=5) == ("s" if replace else None)
    result = rx.finish(*event, {"feature": [1]}, error)
    assert not rx.accepts(*event)
    assert rx.finish(*event, error="duplicate completion") is None
    if replace:
        assert result is None
        assert rx.credit("r") == ("fresh", "fresh_0_0", None)
        assert rx.stream("r") == ("fresh", 5)
        assert rx.full_inputs() is None and rx.pop("r") is None
        _assert_empty(rx)
    elif error:
        assert result == "r"
        ready, finished, metadata, full, failures = rx.drain()
        assert not (ready or finished or metadata or full)
        assert failures["r"][0] == 3 and error in failures["r"][1]
        assert rx.credit("r") is None
        _assert_empty(rx)
    else:
        assert result == "r"
        if not streaming:
            assert rx.full_inputs() == {"r": {"feature": [1]}}
        assert rx.pop("r") == {"feature": [1]}
        assert rx.credit("r") == (("s", "s_0_1", None) if streaming else None)


def test_cancel_fences_before_retirement_and_same_stream_reuse(receiver):
    rx = receiver(1, True, "ar", True, False)
    rx.register("r", "s")
    old = _claim(rx, 0)
    with pytest.raises(RuntimeError, match="authorized stream"):
        rx.accepts(old[0], "other", old[2])
    with pytest.raises(RuntimeError, match="authorized stream"):
        rx.finish(old[0], "s", "s_0_8", {"feature": [9]})
    rx.withdraw("r")
    rx.register("r", "s")
    assert rx.credit("r") is None
    assert rx.finish(*old, error="cancelled") is None
    assert rx.retire("r") == "s"
    rx.register("r", "s")
    new = _claim(rx, 1, index=0)
    assert rx.finish(*old, {"feature": [1]}) is None
    _assert_empty(rx)
    assert rx.finish(*new, {"feature": [2]}) == "r"
    assert rx.pop("r") == {"feature": [2]}
    assert rx.retire("r") == "s"
    assert rx.stream("r") is None
    _assert_empty(rx)


def test_admission_wait_retry_fence_and_quarantine(receiver):
    rx = receiver(1, True, "ar", False, False)
    rx.register("r", "s", client=2)
    assert not rx.bind("r", (37, 1), "busy")
    assert rx.waiting() == ["r"]
    claimed = _claim(rx, 0)
    assert not rx.waiting()
    rx.register("other", "other")
    assert rx.bind("other", (38, 2), "fenced")
    assert "fenced" in rx.drain()[4]["other"][1]
    rx.register("third", "third")
    rx.bind("third", (39, 2), "busy")
    rx.quarantine("runtime failure")
    rx.quarantine("duplicate")
    assert not rx.waiting()
    assert rx.finish(*claimed, error="bad") is None
    failures = rx.drain()[4]
    assert set(failures) == {"r", "third"}
    assert failures["r"][0] == 2 and "runtime failure" in failures["r"][1]
    rx.register("r", "s")
    _assert_empty(rx)
    rx.register("later", "later")
    assert rx.credit("later") is None
    assert "runtime failure" in rx.drain()[4]["later"][1]
    _assert_empty(rx)


@pytest.mark.parametrize("drain_first", [False, True])
@pytest.mark.parametrize("pending", [False, True])
def test_generation_requires_handoff_drain_and_hold_release(receiver, drain_first, pending):
    rx = receiver(2, True, "generation", False, pending)
    rx.register("r", "s")
    rx.finish(*_claim(rx, 0, stage=2), {"codes": {"audio": []}})
    _assert_empty(rx)
    assert rx.peek("r") is None
    codes = torch.tensor([[9, 4], [3, 1]])
    data = {"codes": {"audio": codes}, "meta": {"duplex_perf_chunk": ["8", 6]}}
    rx.finish(*_claim(rx, 1, stage=2), data)
    assert rx.credit("r") is None
    if drain_first:
        signals = rx.drain()
    else:
        assert rx.pop("r") == data
    assert rx.credit("r") is None
    if drain_first:
        assert rx.pop("r") == data
    else:
        signals = rx.drain()
    update = SchedulingMetadataUpdate(prompt_token_ids=(9, 4, 3, 1), duplex_perf_chunk=(8, 6))
    assert signals == ({"r"}, set(), {"r": update}, set(), {})
    assert rx.pop("r") is None
    if pending:
        rx.hold("r", True)
        assert rx.credit("r") is None
        rx.hold("r", False)
    rx.finish(*_claim(rx, 2, stage=2), {"meta": {"finished": torch.tensor(True), "skip_generation": True}})
    assert rx.drain() == (
        {"r"},
        {"r"},
        {"r": SchedulingMetadataUpdate(input_terminal=True, skip_generation=True)},
        set(),
        {},
    )
    assert rx.credit("r") is None
    _assert_empty(rx)


@pytest.mark.parametrize("replacement", [False, True])
def test_resumable_pause_preserves_only_stream_identity(receiver, replacement):
    rx = receiver(1, True, "ar", True, False)
    rx.register("r", "s")
    first = {"meta": {"next_stage_prompt_len": 4, "replace_streaming_prompt": True}}
    rx.finish(*_claim(rx, 0), first)
    end = {"ids": {"output": [42]}, "meta": {"is_segment_finished": True, "next_stage_prompt_len": 8}}
    rx.finish(*_claim(rx, 1), end)
    rx.register("r", "s")
    assert rx.credit("r") is None
    expected = SchedulingMetadataUpdate(resize_prompt_to=4, replace_prompt=True, segment_finished=True)
    assert rx.drain() == ({"r"}, set(), {"r": expected}, set(), {})
    assert rx.peek("r")["ids"]["output"] == [42]
    if replacement:
        assert rx.register("r", "new") == "s"
    else:
        rx.resume("r")
    assert rx.peek("r") is None
    _assert_empty(rx)
    event = _claim(rx, 2, stream="new" if replacement else "s", index=0 if replacement else 2)
    rx.finish(*event, {"ids": {"output": [84]}})
    assert rx.pop("r") == {"ids": {"output": [84]}}
    _assert_empty(rx)


def test_receive_exhaustion_cannot_wait_for_an_indefinite_stream(receiver):
    rx = receiver(1, True, "ar", False, False)
    rx.register("r", "s")
    _claim(rx, 0)
    rx.register("other", "other")
    with pytest.raises(RuntimeError, match="rust_recv_slots"):
        rx.bind("other", (38, 2), "full")
    assert not rx.waiting()
    assert rx.credit("other") is None
    assert set(rx.drain()[4]) == {"other"}


def test_full_payload_commit_isolates_bad_metadata_and_discarded_input(receiver):
    rx = receiver(1, False, "generation", False, False)
    data = {"codes": {"audio": torch.tensor([3, 4])}, "meta": {"next_stage_prompt_len": 4}}
    rx.register("r", "s")
    rx.finish(*_claim(rx, 0), {"engine_inputs": data})
    rx.register("bad", "bad", client=19)
    rx.finish(*_claim(rx, 1, req="bad", stream="bad", index=0), {"meta": {"next_stage_prompt_ids": ["bad"]}})
    rx.register("inline", "inline", inline={"feature": [3]})
    rx.register("gone", "gone", inline={"feature": [5]})
    rx.withdraw("gone")
    _assert_empty(rx)
    assert rx.pop("r") is None and rx.peek("r") is None
    assert rx.credit("inline") is None
    assert rx.full_inputs() == {"r": data, "inline": {"feature": [3]}}
    assert rx.full_inputs() is None
    ready, finished, metadata, full, failures = rx.drain()
    assert not (ready or finished)
    assert metadata == {"r": SchedulingMetadataUpdate(prompt_token_ids=(3, 4), resize_prompt_to=4)}
    assert full == {"r", "inline"}
    assert set(failures) == {"bad"}
    assert failures["bad"][0] == 19 and "metadata" in failures["bad"][1]
    assert rx.pop("r") == data
    assert rx.pop("inline") == {"feature": [3]}
    assert rx.pop("bad") is rx.pop("gone") is None
    for req, stream in [("r", "s"), ("bad", "bad"), ("inline", "inline")]:
        rx.register(req, stream)
        assert rx.credit(req) is None
    _assert_empty(rx)


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("data", [None, {}, []])
def test_empty_claim_is_one_terminal_failure(receiver, streaming, data):
    rx = receiver(1, streaming, "ar", False, False)
    rx.register("r", "s")
    event = _claim(rx, 0)
    rx.finish(*event, data)
    assert set(rx.drain()[4]) == {"r"}
    assert rx.credit("r") is None and rx.pop("r") is None
    assert rx.finish(*event, data) is None
    _assert_empty(rx)


def test_bad_segment_boundary_cannot_pause_or_publish(receiver):
    rx = receiver(1, True, "generation", True, False)
    rx.register("r", "s")
    bad = {"codes": {"audio": [1]}, "meta": {"is_segment_finished": True, "next_stage_prompt_ids": ["bad"]}}
    rx.finish(*_claim(rx, 0), bad)
    rx.resume("r")
    assert rx.pop("r") is None and rx.credit("r") is None
    ready, finished, updates, full, failures = rx.drain()
    assert not (ready or finished or updates or full)
    assert set(failures) == {"r"}
    _assert_empty(rx)


def test_boundary_only_generation_does_not_replay_dummy_codec_rows(receiver):
    rx = receiver(1, True, "generation", True, True)
    rx.register("r", "s")
    rx.finish(*_claim(rx, 0), {"meta": {"is_segment_finished": True}})
    expected = SchedulingMetadataUpdate(prompt_token_ids=(), segment_finished=True)
    assert rx.drain() == ({"r"}, set(), {"r": expected}, set(), {})
    assert rx.pop("r") == {"meta": {"is_segment_finished": True}}
    rx.resume("r")
    assert rx.credit("r") is None
    rx.hold("r", False)
    assert rx.credit("r") == ("s", "s_0_1", None)
    rx.hold("r", True)
    assert rx.credit("r") is None
    rx.register("r", "next")
    assert rx.credit("r") == ("next", "next_0_0", None)
    rx.hold("r", False)
    rx.finish(*_claim(rx, 1, stream="next", index=0), {"meta": {"finished": True}})
    assert rx.drain()[2]["r"] == SchedulingMetadataUpdate(prompt_token_ids=(), input_terminal=True)


@pytest.mark.parametrize("consume_each", [False, True])
def test_qwen3_thinker_to_talker_matches_python_model_handoff(receiver, consume_each):
    from tests.worker.test_connector_replay import _turn

    reference = object.__new__(OmniRunnerDataPlane)
    reference._send_side_request_payload = {}
    reference._local_stage_payload_cache = {}
    reference._request_ids_mapping = {"r": "turn"}
    reference._lock = threading.Lock()
    reference._async_chunk = True
    reference._model_mode = "ar"

    rx = receiver(1, True, "ar", False, False)
    rx.register("r", "turn")
    chunks = list(_turn())
    assert len(chunks) > 1
    for i, (key, payload) in enumerate(chunks):
        event = _claim(rx, i, stream="turn")
        assert event[2] == key
        rx.finish(*event, payload)
        merged = reference._accumulate_payload("turn", payload)
        reference._local_stage_payload_cache["r"] = merged
        expected = reference._extract_scheduling_metadata_update(merged)
        ready, finished, updates, full, failures = rx.drain()
        assert not (full or failures)
        assert updates.get("r") == expected
        terminal = reference._payload_finished(payload)
        assert bool(ready) == (reference._payload_is_consumable(payload) or terminal)
        assert bool(finished) == terminal
        if consume_each or terminal:
            torch.testing.assert_close(rx.pop("r"), reference.pop_local_stage_payload("r"), rtol=0, atol=0)
            assert rx.pop("r") is None
    assert rx.credit("r") is None


def _span(start, end, dtype=torch.float32):
    return {
        "decode": torch.arange(start, end, dtype=dtype).unsqueeze(1),
        "decode_token_start": start,
        "decode_token_end": end,
        "decode_projection_keys": ["a"],
    }


def test_span_overlap_override_and_model_ack(receiver):
    rx = receiver(1, True, "ar", False, False)
    rx.register("r", "s")
    initial = {
        "embed": {**_span(3, 6), "prefill": torch.ones(1, 2)},
        "ids": {"output": [1], "prompt": [10]},
        "hidden_states": {"output": torch.ones(1, 2)},
        "meta": {"finished": torch.tensor(False), "override_keys": ["snapshot"]},
        "snapshot": [1],
    }
    rx.finish(*_claim(rx, 0), initial)
    next_chunk = {
        "embed": _span(5, 8, torch.float64),
        "ids": {"output": [2], "prompt": [20]},
        "hidden_states": {"output": torch.zeros(1, 2)},
        "meta": {"finished": torch.tensor(False), "override_keys": ["snapshot", ["ids", "prompt"]]},
        "snapshot": [7],
    }
    rx.finish(*_claim(rx, 1), next_chunk)
    rx.finish(*_claim(rx, 2), {"embed": _span(4, 6)})
    merged = rx.pop("r")
    assert merged["snapshot"] == [7] and merged["ids"] == {"prompt": [20], "output": [1, 2]}
    assert merged["hidden_states"]["output"].shape == (2, 2)
    assert merged["embed"]["decode_token_start"] == 3 and merged["embed"]["decode_token_end"] == 8
    torch.testing.assert_close(merged["embed"]["decode"], _span(3, 8)["decode"])
    merged["ids"]["prompt"].append(99)
    rx.drain()
    rx.finish(*_claim(rx, 3), {"ids": {"output": [3]}, "meta": {"next_stage_prompt_len": 12}})
    assert rx.drain() == (set(), set(), {"r": SchedulingMetadataUpdate(resize_prompt_to=12)}, set(), {})
    after_ack = rx.pop("r")
    assert set(after_ack["embed"]) == {"prefill"}
    assert after_ack["ids"] == {"output": [3], "prompt": [20]}
    assert "output" not in after_ack["hidden_states"]
    rx.finish(*_claim(rx, 4), {"embed": _span(8, 9)})
    torch.testing.assert_close(rx.pop("r")["embed"]["decode"], _span(8, 9)["decode"])


def test_bad_ar_metadata_never_commits_partial_accumulation(receiver):
    rx = receiver(1, True, "ar", False, False)
    rx.register("r", "s")
    rx.finish(*_claim(rx, 0), {"ids": {"output": [1]}})
    _assert_empty(rx)
    bad = {"ids": {"output": [2]}, "meta": {"duplex_perf_chunk": [float("inf"), 1]}}
    rx.finish(*_claim(rx, 1), bad)
    assert set(rx.drain()[4]) == {"r"}
    assert rx.pop("r") == {"ids": {"output": [1]}}
    assert rx.credit("r") is None
    _assert_empty(rx)


@pytest.mark.parametrize("resume_first", [False, True])
def test_paused_stream_cannot_escape_quarantine(receiver, resume_first):
    rx = receiver(1, True, "ar", True, False)
    rx.register("r", "s", client=17)
    rx.finish(*_claim(rx, 0), {"meta": {"is_segment_finished": True}})
    rx.drain()
    if resume_first:
        rx.resume("r")
    rx.quarantine("fault")
    rx.resume("r")
    rx.register("r", "s")
    assert rx.credit("r") is None
    failure = rx.drain()[4]["r"]
    assert failure[0] == 17 and "fault" in failure[1]
    rx.quarantine("another fault")
    rx.resume("r")
    assert rx.credit("r") is None
    _assert_empty(rx)


@pytest.mark.parametrize("resumable", [False, True])
def test_resumable_ar_only_reads_current_chunk_meta(receiver, resumable):
    rx = receiver(1, True, "ar", resumable, False)
    rx.register("r", "s")
    rx.finish(*_claim(rx, 0), {"next_stage_prompt_len": 17})
    update = rx.drain()[2].get("r")
    assert update == (None if resumable else SchedulingMetadataUpdate(resize_prompt_to=17))
    rx.finish(*_claim(rx, 1), {"meta": {"next_stage_prompt_len": 23}})
    assert rx.drain()[2]["r"].resize_prompt_to == 23
    rx.finish(*_claim(rx, 2), {"ids": {"output": [2]}})
    assert ("r" in rx.drain()[2]) != resumable


@pytest.mark.parametrize(
    "first,second",
    [((3, 6), (1, 8)), ((3, 6), (7, 9)), ((3, 6), (4, 5)), ((3, 3), (3, 6)), ((3, 6), (6, 6)), ((3, 3), (3, 3))],
    ids=["earlier", "gap", "contained", "empty-initial", "empty-tail", "both-empty"],
)
def test_decode_spans_match_reference(receiver, first, second):
    from vllm_omni.worker.payload_span import merge_tensor_spans

    rx = receiver(1, True, "ar", False, False)
    rx.register("r", "s")
    old, new = _span(first[0], first[1]), _span(second[0], second[1], dtype=torch.float64)
    rx.finish(*_claim(rx, 0), {"embed": old})
    rx.finish(*_claim(rx, 1), {"embed": new})
    result = rx.pop("r")["embed"]
    expected = merge_tensor_spans((old["decode"], *first), (new["decode"], *second))
    if expected is None:
        # A gap uses the general tensor concatenation and latest span labels.
        expected = (torch.cat([old["decode"], new["decode"]]), *second)
    torch.testing.assert_close(result["decode"], expected[0], rtol=0, atol=0)
    assert (result["decode_token_start"], result["decode_token_end"]) == expected[1:]


@pytest.mark.parametrize("resumable", [False, True])
def test_terminal_skip_generation_uses_the_same_metadata_source_as_python(receiver, resumable):
    rx = receiver(1, True, "ar", resumable, False)
    rx.register("r", "s")
    rx.finish(*_claim(rx, 0), {"meta": {"skip_generation": True}})
    _assert_empty(rx)
    incoming = {"meta": {"finished": True}}
    rx.finish(*_claim(rx, 1), incoming)
    reference = object.__new__(OmniRunnerDataPlane)
    reference._async_chunk = True
    reference._model_mode = "ar"
    source = incoming if resumable else rx.peek("r")
    assert rx.drain()[2]["r"] == reference._extract_scheduling_metadata_update(source)
    assert rx.peek("r")["meta"]["skip_generation"]


def test_full_payload_handoff_isolates_top_level_mapping(receiver):
    rx = receiver(1, False, "ar", False, False)
    original = {"feature": torch.ones(2, 3)}
    rx.register("r", "s")
    rx.finish(*_claim(rx, 0), {"engine_inputs": original})
    original["changed"] = True
    staged = rx.full_inputs()["r"]
    assert set(staged) == {"feature"}
    del staged["feature"]
    staged["later"] = True
    delivered = rx.pop("r")
    assert set(delivered) == {"feature"}
    assert delivered["feature"] is original["feature"]


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize(
    "data",
    [
        {"codes": {"audio": [[1], [2, 3]]}, "meta": {"next_stage_prompt_len": True}},
        {"codes": {"audio": [1]}, "meta": {"next_stage_prompt_ids": torch.tensor([[8, 9], [10, 11]])}},
        {"codes": {"audio": [2]}, "meta": {"next_stage_prompt_ids": [[5, "6"], [7]], "next_stage_prompt_len": -3}},
        {"codes": {"audio": torch.empty(0)}, "meta": {"finished": torch.tensor(True), "next_stage_prompt_len": 0}},
        {"codes": {"audio": []}, "meta": {"finished": True, "duplex_perf_chunk": [False, 3]}},
    ],
)
def test_generation_and_full_metadata_match_default_adapter(receiver, streaming, data):
    from vllm_omni.worker.scheduling_metadata_adapter import DefaultSchedulingMetadataAdapter

    reference = object.__new__(OmniRunnerDataPlane)
    reference._async_chunk = streaming
    reference._model_mode = "generation"
    reference._scheduling_metadata_adapter = DefaultSchedulingMetadataAdapter()
    expected = reference._extract_scheduling_metadata_update(data)

    rx = receiver(1, streaming, "generation", False, False)
    rx.register("r", "s")
    rx.finish(*_claim(rx, 0), data)
    if not streaming:
        assert rx.full_inputs() is not None
    actual = rx.drain()[2]["r"]
    assert actual == expected
    assert type(actual.resize_prompt_to) is type(expected.resize_prompt_to)


class _SelfConvertingScalar:
    """Fail safely on a second conversion instead of exhausting the native stack."""

    def __init__(self):
        self.calls = 0

    def tolist(self):
        self.calls += 1
        if self.calls > 1:
            raise AssertionError("scalar was converted twice")
        return self

    def __int__(self):
        return 7


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("standin", [True, False])
def test_prompt_scalar_conversion_is_bounded(receiver, streaming, standin):
    from vllm_omni.worker.scheduling_metadata_adapter import DefaultSchedulingMetadataAdapter

    value = _SelfConvertingScalar() if standin else np.array([7], dtype=np.longdouble)
    data = {"codes": {"audio": [1]}, "meta": {"next_stage_prompt_ids": value}}
    rx = receiver(1, streaming, "generation", False, False)
    rx.register("r", "s")
    rx.finish(*_claim(rx, 0), data)
    if not streaming:
        assert rx.full_inputs() is not None
    actual = rx.drain()[2]["r"]
    assert actual.prompt_token_ids == (7,)
    if standin:
        assert value.calls == 1
    else:
        assert actual == DefaultSchedulingMetadataAdapter().extract(data, model_mode="generation")


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("recursive", [False, True])
def test_prompt_expansion_limit_fails_only_its_owner(receiver, streaming, recursive):
    ids: list[object] = []
    ids.append(ids)
    invalid = ids if recursive else np.empty((1 << 20, 0), dtype=np.int8)
    rx = receiver(1, streaming, "generation", False, False)
    rx.register("r", "s")
    rx.register("ok", "other")
    rx.finish(*_claim(rx, 0), {"codes": {"audio": [1]}, "meta": {"next_stage_prompt_ids": invalid}})
    if not streaming:
        assert rx.full_inputs() is None
    assert "limit" in rx.drain()[4]["r"][1]
    assert rx.credit("r") is None
    assert rx.credit("ok")[:2] == ("other", "other_0_0")
    _assert_empty(rx)


@pytest.mark.parametrize("empty", [[], torch.empty(0, dtype=torch.int64), np.array([], dtype=np.int64)])
def test_nonconsumable_generation_snapshot_does_not_block_credit(receiver, empty):
    rx = receiver(1, True, "generation", False, False)
    rx.register("r", "s")
    rx.finish(*_claim(rx, 0), {"codes": {"audio": empty}})
    assert not rx.drain()[0]
    rx.finish(*_claim(rx, 1), {"codes": {"audio": [9]}})
    assert rx.drain()[0] == {"r"}
    assert rx.pop("r")["codes"]["audio"] == [9]


@pytest.mark.parametrize("drain_first", [False, True])
def test_premature_resume_preserves_unread_generation_audio(receiver, drain_first):
    rx = receiver(1, True, "generation", True, True)
    rx.register("r", "s")
    data = {"codes": {"audio": [2]}, "meta": {"is_segment_finished": True}}
    rx.finish(*_claim(rx, 0), data)
    if drain_first:
        assert rx.drain()[0] == {"r"}
    rx.resume("r")
    assert rx.credit("r") is None
    assert rx.pop("r") == data
    rx.hold("r", False)
    if not drain_first:
        assert rx.credit("r") is None
        assert rx.drain()[0] == {"r"}
    assert rx.credit("r") == ("s", "s_0_1", None)

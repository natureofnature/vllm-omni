# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Native scheduler windows against real Request token buffers."""

import subprocess
import sys
from types import SimpleNamespace

import pytest

from tests.core.sched.test_omni_ar_scheduler_streaming import _make_talker_update, _native_talker_session
from tests.engine import test_orchestrator_async_chunk_prewarm as prewarm
from vllm_omni.core.sched import omni_ar_scheduler as ar
from vllm_omni.engine.orchestrator import _prewarm_prompt_length

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
BACKEND = "VLLM_OMNI_CONNECTOR_BACKEND"
PREFIX = "vllm_omni.model_executor.stage_input_processors."
UNIT = PREFIX + "minicpmo_5_5.tts2code2wav"
QWEN = PREFIX + "qwen3_omni.talker2code2wav_async_chunk"


@pytest.fixture
def native(monkeypatch):
    monkeypatch.setenv(BACKEND, "rust_full")
    return pytest.importorskip("_omni_shm")


def _state(session):
    return (
        list(session._all_token_ids),
        list(session._output_token_ids),
        session.prompt_token_ids.copy(),
        session.num_prompt_tokens,
        session.num_computed_tokens,
        list(session.block_hashes),
    )


@pytest.mark.parametrize("attention", ["sliding_recompute", "full_attention", None, "other"])
@pytest.mark.parametrize(
    "length,explicit,placeholders", [(20, False, 0), (67, False, 0), (68, False, 1), (20, True, 0)]
)
def test_projection_matches_request_mutation_and_confirmed_code_history(
    native, monkeypatch, attention, length, explicit, placeholders
):
    results = []
    for backend in ("python", "rust", "rust_full"):
        monkeypatch.setenv(BACKEND, backend)
        scheduler, session = _native_talker_session(attention, length)
        session.num_output_placeholders = placeholders
        payload = _make_talker_update(20, reserve=10, condition_seq=1).model_intermediate_buffer
        payload["meta"]["replace_streaming_prompt"] = explicit
        result = scheduler._update_native_streaming_prompt(session, payload)
        results.append((result, payload, _state(session)))
    assert results[0] == results[1] == results[2]


def _unexpected(*args):
    pytest.fail("rust_full loaded a Python streaming processor")


@pytest.mark.parametrize("path", [UNIT, QWEN, None])
def test_only_declared_45_hook_owns_the_streaming_window(native, monkeypatch, path):
    # The 5.5 partial intentionally has no attributes of its wrapped function.
    for backend in ("python", "rust", "rust_full"):
        monkeypatch.setenv(BACKEND, backend)
        scheduler, session = _native_talker_session("full_attention", 20)
        scheduler.vllm_config.model_config.custom_process_next_stage_input_func = path
        if backend == "rust_full":
            monkeypatch.setattr(ar, "resolve_obj_by_qualname", _unexpected)
        payload = _make_talker_update(20, reserve=10, condition_seq=1).model_intermediate_buffer
        before = _state(session)
        assert scheduler._update_native_streaming_prompt(session, payload) is None
        assert _state(session) == before and "streaming_prompt_recompute" not in payload["meta"]


def test_repeated_session_updates_use_the_same_bound_native_policy(native, monkeypatch):
    monkeypatch.setattr(ar, "resolve_obj_by_qualname", _unexpected)
    scheduler, session = _native_talker_session("full_attention", 70)
    first = _make_talker_update(20, reserve=10, condition_seq=1)
    scheduler._update_request_as_session(session, first)
    assert session.num_prompt_tokens == 43 and session.num_computed_tokens == 0
    assert first.model_intermediate_buffer["ids"]["streaming_prompt_previous_codes"] == [7, 8, 9]
    assert first.model_intermediate_buffer["meta"]["streaming_prompt_recompute"] is True
    scheduler._free_request_blocks.assert_called_once_with(session)
    assert scheduler._rust_prompt_planner.active
    session.append_output_token_ids([10, 11, 6561])
    session.num_computed_tokens = 45
    scheduler.vllm_config.model_config.custom_process_next_stage_input_func = UNIT
    next_payload = _make_talker_update(20, reserve=10, condition_seq=2).model_intermediate_buffer
    assert scheduler._update_native_streaming_prompt(session, next_payload) is False
    assert next_payload["ids"]["streaming_prompt_previous_codes"] == [10, 11]
    assert session.num_prompt_tokens == 65 and session.num_computed_tokens == 45


@pytest.mark.parametrize("change", ["order", "bool", "reserve", "capacity", "room", "retained", "stale", "truncated"])
def test_invalid_and_superseded_windows_leave_the_request_and_payload_untouched(native, change):
    scheduler, session = _native_talker_session("sliding_recompute", 20)
    model = scheduler.vllm_config.model_config
    payload = _make_talker_update(20, reserve=10, condition_seq=1).model_intermediate_buffer
    if change == "order":
        payload["meta"]["streaming_condition_seq"] = 3
    if change == "bool":
        payload["meta"]["streaming_condition_seq"] = True
    if change == "reserve":
        payload["meta"]["next_stage_generation_tokens"] = 0
    if change == "capacity":
        model.hf_config.max_position_embeddings = 52
    if change == "room":
        scheduler.num_sampled_tokens_per_step = 58
    if change == "retained":
        model.hf_config.max_position_embeddings = model.max_model_len = scheduler.max_model_len = 500
        session.append_output_token_ids([11] * 100)
        session.num_computed_tokens = 124
    if change == "truncated":
        session.num_output_placeholders = 4
    planner = native.PromptPlanner(model)
    if change == "stale":

        def intercept(*args):
            plan = planner.plan(*args)
            session._omni_segment_generation = 3
            return plan

        scheduler._rust_prompt_planner = SimpleNamespace(active=True, plan=intercept)
    before = _state(session)
    with pytest.raises(ValueError):
        scheduler._update_native_streaming_prompt(session, payload)
    assert _state(session) == before
    assert "streaming_prompt_recompute" not in payload["meta"]
    assert "streaming_prompt_previous_codes" not in payload["ids"]


@pytest.mark.parametrize(
    "ids", [[], [11, 12], [151644, 872, 44, 151644, 77091], [151644, 8948, 7, 151644, 872, 1, 2], [1, 2, 151644]]
)
def test_placeholder_sizing_includes_the_last_assistant_and_trailing_delimiter_fallback(native, monkeypatch, ids):
    lengths = []
    for backend in ("python", "rust", "rust_full"):
        monkeypatch.setenv(BACKEND, backend)
        lengths.append(_prewarm_prompt_length(ids))
    assert lengths[0] == lengths[1] == lengths[2]


@pytest.mark.asyncio
async def test_stage_override_wins_after_native_prompt_sizing(native):
    orchestrator = prewarm._orchestrator()
    target = orchestrator.stage_pools[2]
    target.stage_vllm_config.model_config.hf_config = SimpleNamespace(async_chunk_prewarm_prompt_len=17)
    state = prewarm.OrchestratorRequestState(
        request_id="req",
        prompt=prewarm._prompt(None),
        sampling_params_list=prewarm._sampling_params(),
        final_stage_id=2,
    )
    assert await orchestrator._prewarm_async_chunk_stages("req", prewarm._stage0(resumable=False), state)
    assert list(target.submitted[0].prompt_token_ids) == [0] * 17


def test_native_worker_and_orchestrator_need_no_python_processor_imports(native):
    source = """
import sys

class Block:
    def find_spec(self, name, path=None,target=None):
        if name in {
            'vllm_omni.distributed.omni_connectors.adapter',
            'vllm_omni.model_executor.stage_input_processors.minicpmo_4_5_omni',
            'vllm_omni.model_executor.stage_input_processors.minicpmo_5_5',
        }:
            raise AssertionError(name)

sys.meta_path.insert(0,Block())
from tests.core.sched.test_omni_ar_scheduler_streaming import _make_talker_update, _native_talker_session
from vllm_omni.engine.orchestrator import _prewarm_prompt_length
assert _prewarm_prompt_length([151644,872,14])==3
scheduler,session=_native_talker_session("sliding_recompute",20)
payload=_make_talker_update(20,reserve=10,condition_seq=1).model_intermediate_buffer
assert scheduler._update_native_streaming_prompt(session,payload) is True
assert session.num_prompt_tokens==43
"""
    run = subprocess.run([sys.executable, "-c", source], check=False, capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr[-1800:]


def test_startup_requires_declared_prewarm_even_if_no_voice_is_provided(native):
    from vllm_omni.worker.rust_full import _verify_prewarm

    path = PREFIX + "minicpmo_4_5_omni.code2wav_prewarm_payload"
    hook = native.PrewarmPolicy(path)
    _verify_prewarm(native, None, None)
    _verify_prewarm(native, path, hook)
    assert hook({}) is None
    with pytest.raises(ValueError, match="Missing declared"):
        _verify_prewarm(native, path, None)
    for expected, processor in ((None, hook), (path, lambda _: None), (path + "invalid", hook)):
        with pytest.raises(ValueError, match="Unsupported"):
            _verify_prewarm(native, expected, processor)


@pytest.mark.parametrize("position", [19, 25])
def test_direct_append_rejects_a_prefix_outside_the_materialized_range(native, position):
    scheduler, session = _native_talker_session("full_attention", 20)
    session.num_computed_tokens = position
    before = _state(session)
    payload = _make_talker_update(5, condition_seq=1).model_intermediate_buffer
    with pytest.raises(ValueError, match="confirmed token prefix"):
        scheduler._update_native_streaming_prompt(session, payload)
    assert _state(session) == before
    assert "streaming_prompt_recompute" not in payload["meta"]


def test_real_scheduler_resolves_placeholders_before_full_attention_append(native, monkeypatch):
    results = []
    for backend in ("python", "rust", "rust_full"):
        monkeypatch.setenv(BACKEND, backend)
        scheduler, session = _native_talker_session("full_attention", 20)
        session.num_output_placeholders = 1
        update = _make_talker_update(5, condition_seq=1)
        if backend == "rust_full":
            with pytest.raises(ValueError, match="confirmed token prefix"):
                scheduler._update_native_streaming_prompt(session, update.model_intermediate_buffer)
        assert scheduler._update_request_as_session(session, update)
        assert session.num_output_placeholders == 0
        assert session.num_computed_tokens == 22
        assert session.num_prompt_tokens == len(session._all_token_ids) == 27
        assert update.model_intermediate_buffer["ids"]["streaming_prompt_previous_codes"] == [7, 8]
        results.append(_state(session))
    assert results[0] == results[1] == results[2]


@pytest.mark.parametrize("legacy_prompt", [None, [151644, 872, 11]])
def test_replace_without_a_declared_length_keeps_legacy_append_semantics(native, monkeypatch, legacy_prompt):
    results = []
    for backend in ("python", "rust", "rust_full"):
        monkeypatch.setenv(BACKEND, backend)
        scheduler, session = _native_talker_session("full_attention", 20)
        payload = {
            "native_duplex": True,
            "ids": {"prompt": legacy_prompt},
            "meta": {"streaming_condition_seq": 1, "replace_streaming_prompt": True},
        }
        assert scheduler._update_native_streaming_prompt(session, payload) is False
        assert session.num_prompt_tokens == (26 if legacy_prompt else 20)
        assert session.num_computed_tokens == 23
        results.append((_state(session), payload))
    assert results[0] == results[1] == results[2]


@pytest.mark.parametrize("attention", ["sliding_recompute", "full_attention"])
@pytest.mark.parametrize("lookahead", [0, 1])
def test_scheduler_discards_hashes_that_included_the_removed_eos(native, monkeypatch, attention, lookahead):
    from vllm.utils.hashing import sha256
    from vllm.v1.core import kv_cache_utils

    monkeypatch.setattr(kv_cache_utils, "NONE_HASH", sha256("mini"), raising=False)
    scheduler, session = _native_talker_session(attention, 20 + lookahead)
    scheduler.hash_block_size = 4
    scheduler.num_hash_lookahead_tokens = lookahead
    hasher = kv_cache_utils.get_request_block_hasher(4, sha256, lookahead)
    session._block_hasher = hasher
    session.update_block_hashes()
    original = session.block_hashes.copy()
    assert len(original) == 6
    update = _make_talker_update(20, condition_seq=1)
    assert scheduler._update_request_as_session(session, update)
    hashes = session.block_hashes.copy()
    assert len(hashes) > 6 and hashes[5] != original[5]
    session.block_hashes.clear()
    assert hashes == hasher(session)


def test_prewarm_requires_integer_ids_but_retains_a_trailing_start_fallback(native):
    assert _prewarm_prompt_length([1, 2, 151644]) == 3
    # Deliberate strictness: only the legacy incomplete role is recoverable.
    with pytest.raises(TypeError):
        native.prewarm_prompt_length([None])

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Scheduler-side application of a validated native streaming window."""

from typing import Any

from vllm.v1.request import Request

from vllm_omni.engine.worker_stream import native_streams_enabled


def bind_prompt_planner(model: Any) -> Any:
    if not native_streams_enabled():
        return None
    from _omni_shm import PromptPlanner

    return PromptPlanner(model)


def _stamp(session: Request) -> tuple:
    return (
        session.request_id,
        getattr(session, "_omni_segment_generation", None),
        session.num_prompt_tokens,
        session.num_computed_tokens,
        getattr(session, "num_output_placeholders", 0) or 0,
        len(session._all_token_ids),
        len(session.prompt_token_ids) if session.prompt_token_ids is not None else None,
    )


def apply_prompt_plan(
    planner: Any,
    session: Request,
    payload: dict[str, Any],
    limit: int,
    room: int,
    hash_block_size: int,
    hash_lookahead: int,
) -> bool | None:
    """Keep all token-buffer, prefix and block-hash mutation on the scheduler."""
    if not planner.active:
        return None
    stamp = _stamp(session)
    previous = getattr(session, "model_intermediate_buffer", None)
    output = list(session._all_token_ids[session.num_prompt_tokens :])
    plan = planner.plan(
        previous,
        payload,
        session.num_prompt_tokens,
        session.num_computed_tokens,
        getattr(session, "num_output_placeholders", 0) or 0,
        output,
        limit,
        room,
    )
    if plan is None:
        return None
    prompt = plan.prompt
    codes = plan.previous_codes
    if (
        stamp != _stamp(session)
        or previous is not getattr(session, "model_intermediate_buffer", None)
        or output != list(session._all_token_ids[session.num_prompt_tokens :])
    ):
        raise ValueError("stale native streaming prompt after a segment or token change")
    if session.prompt_token_ids is None:
        raise ValueError("native streaming prompt requires a token session")
    if not plan.replace and len(session.prompt_token_ids) != session.num_prompt_tokens:
        raise ValueError("streaming prompt append requires a consistent token prefix")
    payload.setdefault("ids", {})["streaming_prompt_previous_codes"] = codes
    payload["meta"]["streaming_prompt_recompute"] = plan.recompute
    if prompt is None:
        return False
    session._output_token_ids.clear()
    if plan.replace:
        del session._all_token_ids[:]
        # update_block_hashes() only extends the existing chain. Discard
        # everything invalidated by replacement before adding new blocks.
        session.truncate_block_hashes(hash_block_size, hash_lookahead)
        session._all_token_ids.extend(prompt)
        session.prompt_token_ids = prompt
        session.num_computed_tokens = 0
        session.num_prompt_tokens = plan.projected
        session.update_block_hashes()
        return True
    del session._all_token_ids[session.num_computed_tokens :]
    session.truncate_block_hashes(hash_block_size, hash_lookahead)
    session.prompt_token_ids.extend(codes)
    session._all_token_ids.extend(prompt)
    session.prompt_token_ids.extend(prompt)
    session.update_block_hashes()
    session.num_prompt_tokens = plan.projected
    return False

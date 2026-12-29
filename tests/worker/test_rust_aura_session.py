# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Exercise native handoffs on the real duplex runner and request lifecycle."""

from dataclasses import replace
from io import BytesIO
from types import SimpleNamespace

import pybase64
import pytest
from PIL import Image

from tests.engine.duplex.test_response_judge import _ChatTokenizer
from tests.engine.test_duplex_orchestrator import (
    SESSION_ID,
    _append_audio,
    _build,
    _close,
    _encode_audio,
    _open,
    _settle,
    _submit,
)
from tests.model_executor.models.aura_omni.duplex.test_response_judge_stage import _judged_plugin
from tests.worker.test_rust_aura_bridge import ASR, SPEECH, _model
from vllm_omni.engine.duplex import commands, response_judge
from vllm_omni.engine.duplex.contracts import DuplexFence, DuplexStageRequestContext
from vllm_omni.engine.duplex.delivery import DuplexOutputBuffer
from vllm_omni.engine.duplex_orchestrator import DuplexOrchestrator
from vllm_omni.engine.orchestrator import build_engine_core_request_from_tokens
from vllm_omni.model_executor.models.aura_omni.duplex import history
from vllm_omni.model_executor.models.aura_omni.duplex.plugin import AURA_SILENT_TOKEN_ID, AuraDuplexPlugin
from vllm_omni.worker.rust_full import resolve_input_processor

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _output(request_id, text, token=7):
    return SimpleNamespace(
        request_id=request_id, finished=True, outputs=[SimpleNamespace(text=text, token_ids=[token])]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("judged", [False, True])
async def test_two_session_turns_reject_late_asr_after_close(monkeypatch, judged):
    native = pytest.importorskip("_omni_shm")
    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", "rust_full")
    monkeypatch.setattr(history, "_STORE", {})
    plugin = _judged_plugin() if judged else AuraDuplexPlugin(_encode_audio)
    stage = 2 if judged else 1
    orchestrator, clients, rpc_q, _ = _build(stages=stage + 3, plugin=plugin)
    entry = ASR
    forward = ASR
    if judged:
        entry = ASR.replace("asr2aura", "asr2judge")
        forward = ASR.replace("asr2aura", "judge2aura")
        orchestrator.stage_metadata[1].custom_process_input_func = resolve_input_processor(entry)
        orchestrator.stage_metadata[1].engine_input_source = [0]
        orchestrator.stage_pools[1].stage_vllm_config.model_config.hf_config = SimpleNamespace()
        monkeypatch.setattr("vllm.tokenizers.cached_tokenizer_from_config", lambda config: _ChatTokenizer())

        def reject(*a, **kw):
            pytest.fail("legacy response judge called")

        monkeypatch.setitem(response_judge._FORMATS, "chat_yes_no", (reject, reject))
    metadata = orchestrator.stage_metadata[stage]
    metadata.custom_process_input_func = resolve_input_processor(forward)
    metadata.requires_multimodal_data = True
    metadata.engine_input_source = [stage - 1]
    orchestrator.stage_pools[stage].stage_vllm_config.model_config.multimodal_config = _model(1).multimodal_config
    output_buffer = DuplexOutputBuffer(max_bytes=2 * 1024 * 1024, max_events=512)

    def process_inputs(**kwargs):
        return build_engine_core_request_from_tokens(
            request_id=kwargs["request_id"],
            prompt={"prompt_token_ids": [1, 2]},
            params=kwargs["params"],
            model_config=orchestrator.stage_pools[0].stage_vllm_config.model_config,
            resumable=kwargs["resumable"],
        )

    monkeypatch.setattr(
        orchestrator, "_get_stage_input_processor", lambda stage_id: SimpleNamespace(process_inputs=process_inputs)
    )
    monkeypatch.setattr(ASR, lambda *a, **kw: pytest.fail("legacy ASR bridge"))
    frame = BytesIO()
    Image.new("RGB", (8, 8)).save(frame, format="PNG")
    append = replace(_append_audio(), video_frames=(pybase64.b64encode(frame.getvalue()).decode("ascii"),))
    before = native.engine_edge_counts()[entry]
    decisions = native.aura_judge_counts()
    requests = []
    try:
        assert (await _open(orchestrator, rpc_q, modalities=("text", "audio"), output_buffer=output_buffer)).ok
        for i, text in enumerate(["first", "second"]):
            await _submit(orchestrator, append)
            await _submit(orchestrator, commands.Commit(final=True, create_response=True))
            assert clients[0].add_request_calls, [
                str((await output_buffer.get()).type) for _ in range(output_buffer.pending_events)
            ]
            request_id = clients[0].add_request_calls[-1][0].request_id
            requests.append(request_id)
            state = orchestrator.request_states[request_id]
            assert (
                state.prompt["additional_information"]["session_id"]
                == SESSION_ID
                == state.streaming.bridge_states["duplex"]["session_id"]
            )
            await orchestrator._handle_processed_outputs(0, 0, [_output(request_id, text)])
            await _settle(orchestrator)
            if judged:
                await orchestrator._handle_processed_outputs(1, 0, [_output(request_id, "NO" if i else "YES")])
                await _settle(orchestrator)
                if i:
                    assert request_id not in orchestrator.request_states
                    assert len(clients[stage].add_request_calls) == 1
                    owner = history._STORE[SESSION_ID]
                    assert owner.pending_user != text
                    assert all(turn["content"] != text for turn in owner.messages)
                    events = [await output_buffer.get() for _ in range(output_buffer.pending_events)]
                    listens = [e.to_realtime() for e in events if e.type == "response.listen"]
                    assert listens[-1]["response"]["metadata"]["vllm_omni"]["listen_source"] == "response_judge"
                    continue
            assert history._STORE[SESSION_ID].pending_user == text
            assert len(clients[1].add_request_calls) == i + 1
            await orchestrator._handle_processed_outputs(
                stage, 0, [_output(request_id, "<|silent|>", AURA_SILENT_TOKEN_ID)]
            )
            await _settle(orchestrator)
            assert request_id not in orchestrator.request_states
        assert len(set(requests)) == 2
        assert (await _close(orchestrator, rpc_q)).ok
        for request_id in requests:
            await orchestrator._handle_processed_outputs(0, 0, [_output(request_id, "late")])
            if judged:
                await orchestrator._handle_processed_outputs(1, 0, [_output(request_id, "YES")])
                assert len(clients[stage].add_request_calls) == 1
        assert SESSION_ID not in history._STORE
        after = native.engine_edge_counts()[entry]
        if judged:
            delta = {k: v - decisions[k] for k, v in native.aura_judge_counts().items()}
            assert delta == {"attempts": 2, "errors": 0, "rejected": 1}
        assert after["attempts"] == before["attempts"] + 2 and after["errors"] == before["errors"]
    finally:
        await orchestrator.session_manager.shutdown()


def _append(fence):
    plan = AuraDuplexPlugin(_encode_audio).plan_append(
        request_id="r",
        fence=fence,
        session_config={},
        runtime_config={},
        seq=1,
        turn_seq=1,
        payload={"audio": pybase64.b64encode(_append_audio().audio).decode("ascii")},
        final=True,
        sampling_params=None,
    )
    prompt = dict(plan.prompt)
    prompt["additional_information"]["tts_pass_token_ids"] = True
    return prompt


def _stream(fence):
    context = DuplexStageRequestContext(
        request_id="r",
        session_id=fence.session_id,
        fence=fence,
        stage_id=0,
        final_stage_id=3,
        config_generation=0,
        sampling_params=(),
    )
    state = SimpleNamespace(streaming=SimpleNamespace(enabled=False, bridge_states={}))
    DuplexOrchestrator._sync_bridge_state(state, context)
    return state.streaming


@pytest.mark.parametrize("stale", [DuplexFence("a", 1, 1), DuplexFence("a", 0, 2), DuplexFence("b", 1, 2)])
def test_plugin_handoff_checks_prompt_tags_even_when_context_stays_current(monkeypatch, stale):
    pytest.importorskip("_omni_shm")
    monkeypatch.setattr(history, "_STORE", {})
    asr = resolve_input_processor(ASR)
    speech = resolve_input_processor(SPEECH)
    for turn in [1, 2]:
        live = DuplexFence("a", 1, turn)
        context = _stream(live)
        asr([_output("r", str(turn))], _append(live), True, context)
    late = _append(stale)
    for bridge in [asr, speech]:
        with pytest.raises(RuntimeError, match="stale"):
            bridge([_output("r", "late")], late, bridge is asr, context)
    assert list(history._STORE) == ["a"] and history._STORE["a"].pending_user == "2"


@pytest.mark.parametrize("path", [ASR, SPEECH])
@pytest.mark.parametrize("replacement", [False, True])
def test_callback_cannot_change_or_erase_staged_turn_tags(monkeypatch, path, replacement):
    pytest.importorskip("_omni_shm")
    monkeypatch.setattr(history, "_STORE", {})
    current = DuplexFence("a", 1, 2)
    prompt = _append(current)

    class Completion:
        cumulative_token_ids = [7]

        @property
        def text(self):
            if replacement:
                prompt["additional_information"] = {}
            else:
                prompt["additional_information"]["turn_id"] = 3
            return "late"

    output = SimpleNamespace(request_id="r", outputs=[Completion()])
    with pytest.raises(RuntimeError, match="stale|changed sessions"):
        resolve_input_processor(path)([output], prompt, path == ASR, _stream(current))
    assert not history._STORE

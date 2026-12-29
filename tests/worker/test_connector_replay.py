# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Replay deterministic Qwen3 Thinker outputs through the standalone runtime."""

import time
import uuid
from collections import defaultdict
from types import SimpleNamespace

import pytest
import torch

from vllm_omni.data_entry_keys import to_dict
from vllm_omni.distributed.omni_connectors.utils.serialization import OmniSerde
from vllm_omni.model_executor.stage_input_processors.qwen3_omni import thinker2talker_async_chunk

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _turn():
    # Real processor, small synthetic hidden layers. Include prefill, a
    # subsequent decode and the terminal step in the same external stream.
    prompt = [151644, 872, 5, 6, 151645, 151644, 77091, 198]
    eos = 151645
    manager = SimpleNamespace(
        put_req_chunk=defaultdict(int),
        request_payload={},
        connector=None,
        model_config=None,
        _pending_streaming_prefills={},
        vllm_config=SimpleNamespace(weight_transfer_config=None, lora_config=None),
        config=SimpleNamespace(
            hf_config=SimpleNamespace(
                im_start_token_id=151644,
                user_token_id=872,
                talker_config=SimpleNamespace(accept_hidden_layer=24),
                thinker_config=SimpleNamespace(audio_token_id=151675, image_token_id=151655, video_token_id=151656),
            )
        ),
    )
    generated = [11, 12, 13, eos]
    for step, token in enumerate(generated):
        history = generated[: step + 1]
        request = SimpleNamespace(
            external_req_id="turn",
            prompt_token_ids=prompt,
            output_token_ids=history,
            all_token_ids=prompt + history,
            output_token_count=len(history),
            last_output_token_id=token,
            resumable=False,
            additional_information=None,
            sampling_params=SimpleNamespace(all_stop_token_ids={eos}, max_tokens=64),
        )
        rows = len(prompt) if not step else 1
        hidden = torch.arange(rows * 16, dtype=torch.bfloat16).reshape(rows, 16) + step
        chunk = thinker2talker_async_chunk(
            manager,
            {
                "hidden_states": {"layers": {0: hidden, 24: hidden + 1}},
                "embed": {
                    "tts_bos": hidden[:1],
                    "tts_eos": hidden[:1] + 2,
                    "tts_pad": hidden[:1] + 3,
                },
            },
            request,
            is_finished=token == eos,
        )
        if chunk is not None:
            key = f"turn_0_{manager.put_req_chunk['turn']}"
            manager.put_req_chunk["turn"] += 1
            yield key, to_dict(chunk)


def test_native_codec_replays_thinker_payloads():
    native = pytest.importorskip("_omni_shm")
    reference = OmniSerde()
    chunks = list(_turn())
    assert chunks and any("decode" in payload.get("embed", {}) for _, payload in chunks[1:])
    for _, chunk in chunks:
        wire = native.encode_payload(chunk)
        expected = reference.serialize(chunk)
        assert wire == expected
        torch.testing.assert_close(native.decode_payload(expected), chunk, rtol=0, atol=0)
        torch.testing.assert_close(reference.deserialize(wire), chunk, rtol=0, atol=0)


@pytest.mark.parametrize("atomic", [False, True])
def test_replay_thinker_to_talker(atomic):
    runtime = pytest.importorskip("_omni_shm").Runtime
    scope = uuid.uuid4().hex
    codec = OmniSerde()
    chunks = list(_turn())
    assert "prefill" in chunks[0][1]["embed"]
    assert any("decode" in payload.get("embed", {}) for _, payload in chunks[1:])
    assert chunks[-1][1]["meta"]["finished"]
    tx = runtime(scope, 0, atomic, len(chunks), 1)
    rx = runtime(scope, 1, atomic, 1, 1)
    try:
        deadline = time.monotonic() + 5
        for i, (key, data) in enumerate(chunks):
            assert key == f"turn_0_{i}"
            op = (1, i + 1)
            assert tx.try_send(op, "turn", 1, key, codec.serialize(data), deadline, 3) == "accepted"
        for i, (key, data) in enumerate(chunks):
            op = (1, i + 1)
            assert tx.wait_send(op) == ("published", False, None)
            assert tx.ack(op)
            assert rx.authorize_recv(op, "turn", key, None, deadline) == "accepted"
            while True:
                (event,) = rx.wait_events(1)
                if event[3] != "control":
                    break
                assert event[4] == "space"
            assert event[:5] == (op, "turn", key, "recv", "claimed")
            assert event[5] == codec.serialize(data)
            torch.testing.assert_close(codec.deserialize(event[5]), data, rtol=0, atol=0)
            assert rx.ack(op)
        assert tx.cleanup("turn", 1) == 0
    finally:
        assert tx.close() == rx.close() == "clean"

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MRv2 SHM edge ownership, codec ramp and peer loss on CPU."""

import hashlib
import os
import queue
import select
import subprocess
import sys
import time
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from vllm_omni.core.sched.output import OmniChunkRecvHandle
from vllm_omni.worker.omni_data_plane import OmniRunnerDataPlane

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture(autouse=True)
def backend(monkeypatch):
    pytest.importorskip("_omni_shm")
    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", "rust")


def _stage(scope, atomic, stage):
    processors = "vllm_omni.model_executor.stage_input_processors.qwen3_omni."
    config = SimpleNamespace(scheduler_config=SimpleNamespace(max_num_seqs=4), speculative_config=None)
    model = SimpleNamespace(
        stage_id=stage,
        model_stage=("thinker", "talker", "code2wav")[stage],
        async_chunk=True,
        session_mode="turn",
        worker_type="generation" if stage == 2 else "ar",
        supports_pending_generation=stage == 2,
        custom_process_next_stage_input_func=(
            processors + "thinker2talker_async_chunk",
            processors + "talker2code2wav_async_chunk",
            None,
        )[stage],
        stage_connector_config={
            "name": "SharedMemoryConnector",
            "extra": {
                "stage_id": stage,
                "role": "sender" if stage == 0 else "receiver",
                "wakeup_scope": scope,
                "atomic_chunk_shm": atomic,
                "codec_chunk_frames": 4,
                "codec_left_context_frames": 2,
                "codec_chunk_ramp": [1, 2, 4],
                "codec_state_slots": 4,
                "delivery_timeout_s": 5.0,
            },
        },
    )
    return OmniRunnerDataPlane(config, model)


def _request(req_id, wire):
    return SimpleNamespace(
        req_id=req_id, external_req_id=wire, additional_information=None, prompt_token_ids=[10, 11], resumable=False
    )


def _shutdown(stages, scope):
    for stage in stages:
        start = time.monotonic()
        stage.close()
        assert time.monotonic() - start < 6
        assert not stage._rust_connector._bridge.is_alive()
    digest = hashlib.sha256(scope.encode()).hexdigest()[:24]
    assert not list(Path("/dev/shm").glob(f"*omni_shm*_{os.getuid()}_{digest}*"))


@pytest.mark.parametrize("atomic", [False, True])
@pytest.mark.parametrize("talker_first", [False, True])
def test_talker_owns_both_edges_and_respects_codec_ramp(atomic, talker_first):
    scope = uuid.uuid4().hex
    wire = uuid.uuid4().hex
    thinker, talker, decoder = (_stage(scope, atomic, stage) for stage in range(3))
    try:
        for plane in (thinker, talker, decoder):
            assert plane._recv_thread is plane._save_thread is None
        ready: queue.Queue = queue.Queue()
        audio: queue.Queue = queue.Queue()
        talker.set_omni_connector_output_sink(ready.put)
        decoder.set_omni_connector_output_sink(audio.put)
        talker.register_receivers([OmniChunkRecvHandle("middle", wire)])
        decoder.register_receivers([OmniChunkRecvHandle("last", wire)])
        talker.register_request(_request("middle", wire))
        embeddings = torch.ones((1, 8), dtype=torch.bfloat16)
        assert (
            thinker._publish_chunk_cohort(
                [(_request("first", wire), {"embed": {"decode": embeddings}})], wait_for_delivery=True
            )
            == 1
        )
        assert ready.get(timeout=4).chunk_ready_req_ids == {"middle"}
        assert torch.equal(talker.pop_local_stage_payload("middle")["embed"]["decode"], embeddings)

        frames = torch.arange(1, 29, dtype=torch.long).reshape(7, 4)
        for i, frame in enumerate(frames):
            talker.enqueue_outputs(
                req_ids=["middle"],
                sampled_token_ids=[[i + 1]],
                inter_stage_outputs=[{"codes.audio": frame[None], "meta.codec_frame_valid": torch.tensor([True])}],
            )
        talker.drain_outputs()
        assert talker._rust_connector.received == 1 and talker._rust_connector.sent == 3
        for seq, (left, end) in enumerate(((0, 1), (1, 3), (2, 7))):
            if seq:
                decoder.update_pending_generation_recv_hold(["last"], set())
            assert audio.get(timeout=4).chunk_ready_req_ids == {"last"}
            decoder.update_pending_generation_recv_hold(["last"], {"last"})
            data = decoder.pop_local_stage_payload("last")
            assert data["meta"]["chunk_seq"] == seq
            assert data["meta"]["left_context_size"] == left
            assert torch.equal(data["codes"]["audio"], frames[max(0, end - (1 << seq) - left) : end].T.flatten())
            assert not decoder._rust_connector._credits
            assert decoder._rust_connector.received == seq + 1
        # Keep one upstream receive armed and one downstream window unread
        # while closing the shared Talker endpoint in either order.
        talker.request_terminal({"middle"})
        assert talker._rust_connector.sent == 4
        talker.register_receivers([OmniChunkRecvHandle("pending", uuid.uuid4().hex)])
        assert "pending" in talker._rust_connector._credits
    finally:
        _shutdown((talker, thinker, decoder) if talker_first else (decoder, thinker, talker), scope)


@pytest.mark.parametrize("atomic", [True, False])
def test_receiver_death_between_publications(atomic):
    scope = uuid.uuid4().hex
    tx = _stage(scope, atomic, 0)
    script = """
import _omni_shm, signal, sys
rx = _omni_shm.Runtime(sys.argv[1], 1, sys.argv[2] == 'True', 1, 1)
print('ready', flush=True)
signal.pause()
"""
    try:
        with subprocess.Popen([sys.executable, "-c", script, scope, str(atomic)], stdout=subprocess.PIPE) as peer:
            try:
                assert peer.stdout is not None and select.select([peer.stdout], [], [], 8)[0]
                assert peer.stdout.readline() == b"ready\n"
                request = _request("first", uuid.uuid4().hex)
                entries = [(request, {"embed": {"decode": torch.ones(1, 8)}})]
                assert tx._publish_chunk_cohort(entries, wait_for_delivery=True) == 1
            finally:
                peer.kill()
                peer.wait(timeout=5)
        assert tx._publish_chunk_cohort(entries, wait_for_delivery=True) == 0
        assert tx._rust_connector.sent == 1
        assert set(tx.get_omni_connector_output().permanent_send_failures) == {"first"}
        assert not tx._pending_save_reqs and not tx._pending_save_counts
    finally:
        _shutdown((tx,), scope)

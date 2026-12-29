# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MRv2 producer with the real Rust codec, endpoint and SHM peer."""

import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
import torch

from tests.worker.test_rust_qwen3_policy import EOS, PROMPT, _model, _rows
from vllm_omni.core.sched.output import OmniChunkCommit
from vllm_omni.distributed.omni_connectors.utils.serialization import OmniSerializer
from vllm_omni.outputs import OmniModelRunnerOutput

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
MODULE = "vllm_omni.model_executor.stage_input_processors.qwen3_omni."


def _request(req="r", stream="s", **kwargs):
    return SimpleNamespace(req_id=req, external_req_id=stream, prompt_token_ids=PROMPT.copy(), **kwargs)


def _frame(value):
    return {"codes.audio": torch.tensor([[value, value + 10]]), "meta.owned_frame": True}


def _output(rows, *, ids=None, tokens=None, **kwargs):
    return OmniModelRunnerOutput(
        req_ids=ids or ["r"],
        sampled_token_ids=tokens or [[] for _ in rows],
        sampled_token_ids_materialized=True,
        prompt_logprobs_dict={},
        pooler_output=rows,
        inter_stage_outputs=rows,
        **kwargs,
    )


def _publish(sender, output):
    sender.publish_output(output, sender.reserve_outputs(output.req_ids))


def _wait(condition):
    end = time.monotonic() + 5
    while not condition():
        if time.monotonic() > end:
            pytest.fail("producer did not make progress")
        time.sleep(0.002)


class _Stage:
    def __init__(self, rust, atomic, *, stage=1, streaming=True, mode="ar", dflash=False, capacity=8, **overrides):
        self.rust = rust
        self.stage = stage
        self.extra = {
            "wakeup_scope": uuid.uuid4().hex,
            "atomic_chunk_shm": atomic,
            "rust_send_slots": 1,
            "codec_chunk_frames": 1,
            "delivery_timeout_s": 3,
            **overrides,
        }
        self.config = _model()
        self.config.stage_id = stage
        self.config.async_chunk = streaming
        self.config.supports_resumable_speech = True
        self.endpoint = rust.Endpoint(stage, mode, streaming, self.extra, 8, resumable=streaming)
        self.peer = rust.ShmBackend(self.extra["wakeup_scope"], stage + 1, atomic)
        self.vllm = SimpleNamespace(speculative_config=SimpleNamespace(method="dflash") if dflash else None)
        processor = None
        if stage < 2:
            edge = "thinker2talker" if stage == 0 else "talker2code2wav"
            processor = MODULE + edge + ("_async_chunk" if streaming else "_full_payload")
        self.sender = rust.Producer(self.endpoint, self.vllm, self.config, self.extra, processor, capacity)
        self.errors: list[Exception] = []
        self.threads = []
        self.expect_fault = False

        def run(pump):
            try:
                pump()
            except Exception as error:
                self.errors.append(error)

        for pump in (self.endpoint.run, self.sender.run):
            thread = threading.Thread(target=run, args=(pump,))
            thread.start()
            self.threads.append(thread)

    def close(self):
        self.sender.close()
        self.threads[1].join(5)
        status = self.endpoint.close()
        self.threads[0].join(5)
        self.peer.close()
        assert all(not thread.is_alive() for thread in self.threads)
        assert status == ("quarantined" if self.expect_fault else "clean")
        assert not self.errors
        assert self.sender.stats()["active"] == self.sender.stats()["reserved"] == 0
        assert self.endpoint.counters()["retiring"] == 0

    def claim(self, index, stream="s", *, missing=False):
        status, data, reason = self.peer.claim(f"{stream}_{self.stage}_{index}")
        if missing:
            assert status == "miss", reason
            return None
        assert status == "claimed", reason
        return self.rust.decode_payload(data)


@pytest.fixture(params=[False, True], ids=["locked", "atomic"])
def start(request):
    rust = pytest.importorskip("_omni_shm")
    owned = []

    def factory(**kwargs):
        stage = _Stage(rust, request.param, **kwargs)
        owned.append(stage)
        return stage

    yield factory
    for stage in reversed(owned):
        stage.close()


def test_cohort_fifo_one_send_slot_and_terminal_after_late_copy(start):
    stage = start()
    sender = stage.sender
    sender.register_request(_request())
    sender.register_request(_request("b", "other"))
    ids = ["r", "b"]
    first = sender.reserve_outputs(ids)
    second = sender.reserve_outputs(ids)
    sender.request_terminal(set(ids))
    assert sender.request_terminal(set(ids)) == 0
    assert sender.reserve_outputs(ids) == 0
    sender.publish_output(_output([_frame(2), _frame(8)], ids=ids), second)
    assert sender.stats()["reserved"] == 2
    stage.claim(0, missing=True)
    output = _output([_frame(1), _frame(7)], ids=ids, _duplex_perf_chunks={"r": (1, 11)})
    sender.publish_output(output, first)
    sender.drain_outputs()
    assert output.inter_stage_outputs is output.pooler_output is None
    for stream, expected in (("s", [1, 2]), ("other", [7, 8])):
        for index, value in enumerate(expected):
            packet = stage.claim(index, stream)
            assert packet["codes"]["audio"].tolist()[index] == value
            assert packet["meta"].get("duplex_perf_chunk") == ([1, 11] if (stream, index) == ("s", 0) else None)
        assert stage.claim(2, stream)["meta"]["finished"]
    assert not sender.drain_failures()
    assert stage.endpoint.counters()["sent"] == 6
    assert sender.stats()["active"] == 0


def test_capacity_wait_does_not_adopt_reused_request_id(start):
    stage = start(capacity=1)
    sender = stage.sender
    sender.register_request(_request())
    old = sender.reserve_outputs(["r"])
    with ThreadPoolExecutor(max_workers=1) as pool:
        waiting = pool.submit(sender.reserve_outputs, ["r"])
        _wait(lambda: sender.stats()["waiters"] == 1)
        assert not waiting.done()
        sender.abort_requests({"r"})
        sender.register_request(_request(stream="replacement"))
        assert waiting.result(timeout=3) == 0
    successor = sender.reserve_outputs(["r"])
    sender.fail(old, "stale materializer")
    sender.publish_output(_output([_frame(1)]), old)
    assert sender.stats()["reserved"] == 1
    sender.publish_output(_output([_frame(2)]), successor)
    sender.drain_outputs()
    stage.claim(0, missing=True)
    assert stage.claim(0, "replacement")["codes"]["audio"].tolist() == [2, 12]


@pytest.mark.parametrize("where", ["build", "encode"])
def test_abort_during_tensor_work_and_reuse_before_cleanup(start, monkeypatch, where):
    stage = start()
    sender = stage.sender
    sender.register_request(_request())
    sender.register_request(_request("b", "other"))
    entered = threading.Event()
    release = threading.Event()
    target, name = (torch, "cat") if where == "build" else (torch.Tensor, "numpy")
    original = getattr(target, name)

    def blocked(*args, **kwargs):
        if threading.current_thread() is stage.threads[1] and not entered.is_set():
            entered.set()
            assert release.wait(5)
        return original(*args, **kwargs)

    monkeypatch.setattr(target, name, blocked)
    _publish(sender, _output([_frame(1), _frame(2)], ids=["r", "b"]))
    try:
        assert entered.wait(5)
        sender.abort_requests({"r"})
        sender.register_request(_request(stream="fresh"))
        _publish(sender, _output([_frame(3)]))
    finally:
        release.set()
    sender.drain_outputs()
    stage.claim(0, missing=True)
    assert stage.claim(0, "fresh")["codes"]["audio"].tolist() == [3, 13]
    assert stage.claim(0, "other")["codes"]["audio"].tolist() == [2, 12]
    assert not sender.drain_failures()
    assert stage.endpoint.counters()["retiring"] == 0


def test_materialization_error_fences_queue_without_leaking_reservation(start):
    stage = start()
    stage.expect_fault = True
    sender = stage.sender
    sender.register_request(_request())
    token = sender.reserve_outputs(["r"])
    sender.request_terminal({"r"})
    sender.fail(token, "materializer failed")
    sender.fail(token, "duplicate")
    with pytest.raises(RuntimeError, match="materializer failed"):
        sender.drain_outputs()
    assert sender.fault() == "materializer failed"
    _wait(lambda: sender.stats()["reserved"] == 0)
    stage.claim(0, missing=True)


def test_local_builder_error_wakes_and_keeps_siblings_live(start):
    stage = start(stage=0)
    sender = stage.sender
    sender.register_request(_request(client_index=7))
    sender.register_request(_request("b", "other"))
    signals = []
    stage.endpoint.set_sink(lambda: signals.append(sender.drain_failures()))
    bad = {
        "hidden_states.layer_0": _rows(1),
        "meta.decode_span": True,
        "meta.committed_token_count": 4,
        "ids.output": [1],
    }
    valid = {"hidden_states.layer_0": _rows(12), "hidden_states.layer_24": _rows(11, 100)}
    _publish(sender, _output([bad, valid], ids=["r", "b"], tokens=[[1], [2]]))
    sender.request_terminal({"r", "b"})
    sender.drain_outputs()
    assert len(signals) == 1 and signals[0]["r"][0] == 7
    assert "Committed token count mismatch" in signals[0]["r"][1]
    stage.claim(0, missing=True)
    assert stage.claim(0, "other")["meta"]["prefill_holds_accept_hidden"]
    assert stage.claim(1, "other")["meta"]["finished"]
    assert sender.fault() is None


def test_segment_commits_sticky_final_segment_reset_and_discard(start):
    stage = start(codec_chunk_frames=2, codec_state_slots=1)
    sender = stage.sender
    sender.register_request(_request(resumable=True, segment_generation=0))
    for i in [1, 2]:
        _publish(sender, _output([_frame(i)], tokens=[[999]], _duplex_perf_chunks={"r": (11, i)}))
    sender.drain_outputs()
    assert sender.stats()["pending_commits"] == 2
    stage.claim(0, missing=True)
    sender.commit_resumable_outputs(
        [OmniChunkCommit("r", [1], segment_finished=True), OmniChunkCommit("r", [], discard=True)]
    )
    sender.register_request(_request(resumable=False, segment_generation=1))
    _publish(sender, _output([_frame(3)]))
    sender.commit_resumable_outputs([OmniChunkCommit("r", [3], request_finished=True)])
    sender.drain_outputs()
    first = stage.claim(0)
    assert first["codes"]["audio"].tolist() == [1, 11]
    assert first["meta"]["is_segment_finished"] and not first["meta"]["finished"]
    assert first["meta"]["duplex_perf_chunk"] == [11, 1]
    last = stage.claim(1)
    assert last["codes"]["audio"].tolist() == [3, 13]
    assert last["meta"]["is_segment_start"] and last["meta"]["finished"]
    assert last["meta"]["chunk_seq"] == 1
    assert sender.stats()["pending_commits"] == sender.stats()["active"] == 0


def test_checkpoint_and_early_terminal_wait_for_scheduler_commit(start):
    stage = start()
    sender = stage.sender
    sender.register_request(_request(resumable=True, segment_generation=0))
    _publish(sender, _output([_frame(10)]))
    sender.reset_request_checkpoint("r", 5)
    _publish(sender, _output([_frame(20)]))
    sender.request_terminal({"r"})
    sender.drain_outputs()
    assert sender.stats()["pending_commits"] == 1
    stage.claim(0, missing=True)
    sender.commit_resumable_outputs([OmniChunkCommit("r", [20])])
    sender.drain_outputs()
    assert stage.claim(0)["codes"]["audio"].tolist() == [20, 30]
    assert stage.claim(1)["meta"]["finished"]
    assert not sender.stats()["active"]


def test_preemption_discards_only_unpublished_dflash_prefill(start):
    stage = start(stage=0, dflash=True)
    sender = stage.sender
    req = _request(resumable=True, segment_generation=0, num_computed_tokens=0)
    sender.register_request(req)

    def committed(payload, tokens):
        _publish(sender, _output([payload]))
        sender.commit_resumable_outputs([OmniChunkCommit("r", tokens)])

    def prefill(n, offset):
        committed({"hidden_states.layer_0": _rows(n, offset), "hidden_states.layer_24": _rows(n, offset + 100)}, [])

    def span(a, b):
        committed(
            {
                "hidden_states.layer_0": _rows(2, a),
                "meta.decode_span": True,
                "meta.committed_token_count": 2,
                "ids.output": [a, b],
            },
            [b],
        )

    prefill(3, 10)
    sender.register_request(req)
    prefill(4, 20)
    prefill(7, 30)
    span(1000, 1001)
    sender.drain_outputs()
    packet = stage.claim(0)
    assert packet["ids"]["all"] == PROMPT + [1000]
    assert packet["embed"]["prefill"].shape == (12, 4)
    torch.testing.assert_close(packet["embed"]["prefill"][:4], _rows(4, 20))
    assert packet["embed"]["decode"].shape == (1, 4)
    prefill(3, 40)
    sender.register_request(req)
    prefill(4, 50)
    span(1002, 1003)
    sender.drain_outputs()
    assert stage.claim(1)["embed"]["prefill"].shape == (5, 4)


def test_full_thinker_replay_prefix_and_special_replace(start):
    from vllm_omni.model_executor.stage_input_processors import qwen3_omni

    replace = qwen3_omni._FULL_PAYLOAD_REPLACE_KEYS
    assert replace == {"embed.tts_bos", "embed.tts_pad", "embed.tts_eos"}
    stage = start(stage=0, streaming=False)
    sender = stage.sender
    sender.register_request(_request())

    def push(start, end, embed, hidden, special, cached=frozenset()):
        payload = {
            "hidden_states": {"layers": {0: embed, 24: hidden}},
            **{key: special for key in replace},
        }
        _publish(
            sender,
            _output(
                [payload],
                tokens=[[100]],
                full_payload_token_ranges={"r": (start, end)},
                full_payload_prefix_cache_keys={"r": cached},
            ),
        )

    push(0, 4, _rows(4), _rows(4, 40), _rows(1, 1))
    sender.register_request(_request(num_computed_tokens=0))
    push(0, 2, _rows(2, 50), _rows(2, 60), _rows(1, 2))
    push(2, 6, _rows(6, 70), _rows(4, 80), _rows(1, 3), frozenset({"hidden_states.layer_0"}))
    sender.drain_outputs()
    stage.claim(0, missing=True)
    sender.request_terminal({"r"})
    sender.drain_outputs()
    packet = stage.claim(0)
    torch.testing.assert_close(packet["embed"]["prefill"], torch.cat([_rows(4), _rows(6, 70)[4:]]))
    torch.testing.assert_close(packet["hidden_states"]["output"], torch.cat([_rows(4, 40), _rows(4, 80)[2:]]))
    for key in replace:
        torch.testing.assert_close(packet["embed"][key.split(".")[1]], _rows(1, 3))
    assert packet["ids"]["all"] == PROMPT + [100] * 3
    assert packet["meta"]["finished"]


def test_full_replay_misalignment_is_local_and_missing_rows_are_diagnosed(start):
    stage = start(streaming=False)
    sender = stage.sender
    sender.register_request(_request())
    sender.register_request(_request("b", "other"))
    _publish(sender, _output([_frame(1)], tokens=[[1]], full_payload_token_ranges={"r": (0, 1)}))
    _publish(sender, _output([_frame(2)], tokens=[[2]], full_payload_token_ranges={"r": (0, 3)}))
    sender.request_terminal({"r", "b"})
    sender.drain_outputs()
    assert "do not align" in sender.drain_failures()["r"][1]
    assert sender.stats()["withheld_full_payloads"] == 1
    assert stage.claim(0, "other")["meta"]["finished"]
    stage.claim(0, missing=True)


@pytest.mark.parametrize("streaming", [True, False])
def test_sample_stop_fences_late_rows_and_full_payload_crop(start, streaming):
    stage = start(streaming=streaming)
    sender = stage.sender
    sender.register_request(
        _request(sampling_params=SimpleNamespace(_all_stop_token_ids={EOS}, stop_token_ids=[], min_tokens=2))
    )
    for v, token in ((1, 1), (2, EOS), (3, 3)):
        _publish(sender, _output([_frame(v)], tokens=[[token]]))
    sender.request_terminal({"r"})
    sender.drain_outputs()
    if streaming:
        assert stage.claim(0)["codes"]["audio"].tolist() == [1, 11]
        assert stage.claim(1)["codes"]["audio"].tolist() == [1, 2, 11, 12]
        assert stage.claim(2)["meta"]["finished"]
        stage.claim(3, missing=True)
    else:
        # Full codec rows use the authoritative output ids and exclude EOS.
        assert stage.claim(0)["codes"]["audio"] == [1, 11]
        stage.claim(1, missing=True)


@pytest.mark.parametrize("streaming", [True, False])
def test_prewarmed_terminal_skip_relay_once_without_model_slot(start, streaming):
    stage = start(streaming=streaming)
    sender = stage.sender
    marker = stage.rust.encode_payload({"meta": {"finished": torch.tensor(True), "skip_generation": True}})
    if streaming:
        stage.endpoint.register("r", "s")
        early = stage.rust.ShmBackend(stage.extra["wakeup_scope"], 0, stage.extra["atomic_chunk_shm"])
        try:
            assert early.publish(1, "s_0_0", marker)[0] == "published"
            _wait(lambda: stage.endpoint.counters()["received"] == 1)
        finally:
            early.close()
    else:
        stage.endpoint.register("r", "s", inline=marker)
        assert "r" in stage.endpoint.full_inputs()
    assert sender.request_terminal({"r"}) == 1
    assert sender.request_terminal({"r"}) == 0
    sender.drain_outputs()
    meta = stage.claim(0)["meta"]
    assert meta["finished"] and meta["skip_generation"]
    assert stage.endpoint.epoch("r") is None
    stage.claim(1, missing=True)


def test_abort_receiver_before_gpu_slot_and_shutdown_while_waiting(start):
    stage = start()
    sender = stage.sender
    stage.endpoint.register("cold", "prewarmed")
    sender.abort_requests({"cold"})
    assert stage.endpoint.epoch("cold") is None
    sender.register_request(_request())
    token = sender.reserve_outputs(["r"])
    sender.request_terminal({"r"})
    sender.close()
    stage.threads[1].join(3)
    assert not stage.threads[1].is_alive()
    assert not sender.stats()["reserved"] and not sender.stats()["active"]
    sender.fail(token, "late materializer")
    assert sender.fault() is None
    stage.claim(0, missing=True)


@pytest.mark.parametrize("serialized", [True, False])
def test_final_routing_tag_and_return_stage_payload(start, serialized):
    stage = start(streaming=False)
    sender = stage.sender

    def metadata(final, inline):
        tags = {"omni_final_stage_id": final, "omni_return_stage_payload": inline}
        if not serialized:
            return tags
        return SimpleNamespace(entries={key: SimpleNamespace(scalar_data=v) for key, v in tags.items()})

    sender.register_request(_request(additional_information=metadata(1, False)))
    sender.register_request(_request("inline", "b", additional_information=metadata(0, True)))
    sender.register_request(_request("other", "c", additional_information=metadata(False, False)))
    ids = ["r", "inline", "other"]
    _publish(sender, _output([_frame(1), _frame(2), _frame(3)], ids=ids, tokens=[[1], [2], [3]]))
    sender.request_terminal(set(ids))
    sender.drain_outputs()
    returned = sender.drain_stage_payloads()
    assert returned.keys() == {"inline"}
    assert OmniSerializer.deserialize(returned["inline"])["codes"]["audio"] == [2, 12]
    assert not sender.drain_stage_payloads()
    stage.claim(0, missing=True)
    stage.claim(0, "b", missing=True)
    assert stage.claim(0, "c")["codes"]["audio"] == [3, 13]


def test_compact_defer_and_eof_do_not_duplicate_audio(start):
    stage = start(talker_compact_frames=True, codec_chunk_frames=3)
    sender = stage.sender
    sender.register_request(_request())
    sender.drain_outputs()
    for i in [1, 2, 3]:
        _publish(sender, _output([_frame(i)]))
        sender.drain_outputs()
    sender.request_terminal({"r"})
    sender.drain_outputs()
    assert sender.stats()["deferred_frames"] == 2
    assert sender.stats()["built"] == sender.stats()["encoded"] == 2
    assert stage.claim(0)["codes"]["audio"].tolist() == [1, 2, 3, 11, 12, 13]
    assert stage.claim(1).keys() == {"meta"}


def test_final_stage_preserves_independent_outputs_and_releases_receiver(start):
    stage = start(stage=2)
    sender = stage.sender
    stage.endpoint.register("r", "s")
    sender.register_request(_request())
    output = _output([_frame(2)], multimodal_outputs=[{"audio": [0.0]}])
    token = sender.reserve_outputs(["r"])
    assert token == 0
    rows = output.pooler_output
    sender.publish_output(output, token)
    assert output.inter_stage_outputs is None and output.pooler_output is rows
    assert output.multimodal_outputs == [{"audio": [0.0]}]
    sender.request_terminal({"r"})
    sender.drain_outputs()
    assert not sender.stats()["active"] and stage.endpoint.epoch("r") is None


def test_reject_foreign_hook_and_unmaterialized_samples(start):
    stage = start()
    cls = stage.rust.Producer
    for hook in ("other.talker2code2wav_async_chunk", MODULE + "talker2code2wav_full_payload", None):
        with pytest.raises(ValueError, match="producer|processor"):
            cls(stage.endpoint, stage.vllm, stage.config, stage.extra, hook)
    sender = stage.sender
    stage.expect_fault = True
    sender.register_request(_request())
    output = _output([_frame(4)])
    output.sampled_token_ids_materialized = False
    with pytest.raises(RuntimeError, match="non-materialized"):
        _publish(sender, output)
    assert output.inter_stage_outputs is output.pooler_output is not None
    assert "non-materialized" in sender.fault()


def test_native_builder_codec_and_cleanup_avoid_python_transport(start, monkeypatch):
    from vllm_omni.distributed.omni_connectors.model_runner.omni_connector_payload_transport import (
        _OmniConnectorPayloadTransportMixin,
    )
    from vllm_omni.model_executor.stage_input_processors import qwen3_omni
    from vllm_omni.worker.omni_data_plane import OmniRunnerDataPlane

    def forbidden(*args, **kwargs):
        pytest.fail("producer entered the Python connector path")

    for method in ("_publish_chunk_cohort", "_build_custom_process_payload", "accumulate_full_payload_output"):
        monkeypatch.setattr(_OmniConnectorPayloadTransportMixin, method, forbidden)
    monkeypatch.setattr(OmniRunnerDataPlane, "_build_chunk_entries", forbidden)
    monkeypatch.setattr(qwen3_omni, "talker2code2wav_full_payload", forbidden)
    stage = start(streaming=False)
    sender = stage.sender
    sender.register_request(_request())
    output = _output([_frame(5)], tokens=[[5]])
    output.pooler_output = [torch.tensor([123])]
    _publish(sender, output)
    assert output.pooler_output[0].item() == 123
    sender.request_terminal({"r"})
    sender.drain_outputs()
    assert stage.claim(0)["codes"]["audio"] == [5, 15]


def test_expired_before_admission_fences_only_one_request(start, monkeypatch):
    stage = start(delivery_timeout_s=0.15)
    sender = stage.sender
    sender.register_request(_request(client_index=6))
    original = torch.Tensor.numpy
    entered = threading.Event()
    released = threading.Event()

    def slow_encode(*args, **kwargs):
        if threading.current_thread() is stage.threads[1] and not entered.is_set():
            entered.set()
            assert released.wait(4)
        return original(*args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "numpy", slow_encode)
    _publish(sender, _output([_frame(1)]))
    try:
        assert entered.wait(5)
        time.sleep(0.2)
    finally:
        released.set()
    sender.drain_outputs()
    failure = sender.drain_failures()["r"]
    assert failure[0] == 6 and "expired" in failure[1]
    sender.register_request(_request("b", "new"))
    _publish(sender, _output([_frame(2), _frame(3)], ids=["r", "b"]))
    sender.drain_outputs()
    assert sender.fault() is None
    stage.claim(0, missing=True)
    assert stage.claim(0, "new")["codes"]["audio"].tolist() == [3, 13]


def test_release_is_deferred_until_last_reserved_output_and_terminal(start):
    stage = start()
    sender = stage.sender
    sender.register_request(_request())
    first = sender.reserve_outputs(["r"])
    sender.request_terminal({"r"})
    assert stage.endpoint.release("s") == 0
    sender.publish_output(_output([_frame(1)]), first)
    sender.drain_outputs()
    assert stage.endpoint.counters()["sent"] == 2
    assert not stage.endpoint.counters()["deferred_releases"]
    stage.claim(0, missing=True)
    stage.claim(1, missing=True)


def test_close_during_blocked_builder_fences_pending_publication(start, monkeypatch):
    stage = start()
    sender = stage.sender
    sender.register_request(_request())
    entered, released = threading.Event(), threading.Event()
    original = torch.cat

    def blocked(*args, **kwargs):
        if threading.current_thread() is stage.threads[1]:
            entered.set()
            assert released.wait(5)
        return original(*args, **kwargs)

    monkeypatch.setattr(torch, "cat", blocked)
    _publish(sender, _output([_frame(1)]))
    try:
        assert entered.wait(5)
        sender.close()
        assert sender.stats()["closed"]
    finally:
        released.set()
    stage.threads[1].join(4)
    assert not stage.threads[1].is_alive()
    stage.claim(0, missing=True)


def test_sink_can_reenter_for_inline_delivery_without_deadlock(start):
    stage = start(streaming=False)
    sender = stage.sender
    captured = []
    sender.register_request(_request(additional_information={"omni_return_stage_payload": True}))

    def consume():
        captured.append(sender.drain_stage_payloads()["r"])
        sender.abort_requests({"r"})

    stage.endpoint.set_sink(consume)
    _publish(sender, _output([_frame(4)], tokens=[[4]]))
    sender.request_terminal({"r"})
    sender.drain_outputs()
    assert len(captured) == 1 and OmniSerializer.deserialize(captured[0])["codes"]["audio"] == [4, 14]
    assert not sender.stats()["active"]
    assert not stage.endpoint.counters()["retiring"]


def test_new_generation_reopens_only_pending_segment_terminal(start):
    stage = start()
    sender = stage.sender
    first = _request(resumable=True, segment_generation=3)
    sender.register_request(first)
    _publish(sender, _output([_frame(1)]))
    sender.request_terminal({"r"})
    sender.drain_outputs()
    sender.register_request(first)
    assert sender.reserve_outputs(["r"]) == 0
    sender.register_request(_request(resumable=True, segment_generation=4))
    token = sender.reserve_outputs(["r"])
    assert token != 0
    sender.publish_output(_output([_frame(2)]), token)
    sender.commit_resumable_outputs(
        [
            OmniChunkCommit("r", [], discard=True),
            OmniChunkCommit("r", [2], request_finished=True),
        ]
    )
    sender.drain_outputs()
    assert stage.claim(0)["codes"]["audio"].tolist() == [2, 12]
    assert not sender.stats()["active"]


@pytest.mark.parametrize("abort", [True, False])
def test_prewarmed_successor_takes_precedence_over_stale_producer(start, abort):
    stage = start(streaming=False)
    sender = stage.sender
    sender.register_request(_request())
    old = sender.reserve_outputs(["r"])
    sender.request_terminal({"r"})
    marker = stage.rust.encode_payload({"meta": {"finished": True, "skip_generation": True}})
    stage.endpoint.register("r", "replacement", inline=marker)
    assert "r" in stage.endpoint.full_inputs()
    if abort:
        sender.abort_requests({"r"})
        assert stage.endpoint.epoch("r") is None
    else:
        assert sender.request_terminal({"r"}) == 1
    sender.publish_output(_output([_frame(42)]), old)
    sender.drain_outputs()
    assert stage.endpoint.epoch("r") is None
    stage.claim(0, missing=True)
    if abort:
        stage.claim(0, "replacement", missing=True)
    else:
        assert stage.claim(0, "replacement")["meta"]["skip_generation"]
    assert not stage.endpoint.counters()["retiring"]


def test_compact_defer_decided_at_build_even_when_sender_was_busy(start, monkeypatch):
    stage = start(talker_compact_frames=True, codec_chunk_frames=3)
    sender = stage.sender
    sender.register_request(_request("busy", "busy"))
    sender.register_request(_request())
    entered, release = threading.Event(), threading.Event()
    original = torch.cat

    def blocked(*args, **kwargs):
        if threading.current_thread() is stage.threads[1] and not entered.is_set():
            entered.set()
            assert release.wait(5)
        return original(*args, **kwargs)

    monkeypatch.setattr(torch, "cat", blocked)
    busy = _output([_frame(7)], ids=["busy"], _duplex_perf_chunks={"busy": (7, 8)})
    _publish(sender, busy)
    sender.request_terminal({"busy"})
    try:
        assert entered.wait(5)
        for i in [1, 2, 3]:
            _publish(sender, _output([_frame(i)]))
        sender.request_terminal({"r"})
    finally:
        release.set()
    sender.drain_outputs()
    assert sender.stats()["deferred_frames"] == 2
    assert sender.stats()["built"] == 4
    assert stage.claim(0, "busy")["codes"]["audio"].tolist() == [7, 17]
    assert stage.claim(0)["codes"]["audio"].tolist() == [1, 2, 3, 11, 12, 13]
    assert stage.claim(1).keys() == {"meta"}


def test_checkpoint_discards_only_drafts_materialized_at_reset(start):
    stage = start()
    sender = stage.sender
    sender.register_request(_request(resumable=True))
    first = sender.reserve_outputs(["r"])
    second = sender.reserve_outputs(["r"])
    sender.publish_output(_output([_frame(2)]), second)
    sender.reset_request_checkpoint("r", 3)
    sender.publish_output(_output([_frame(1)]), first)
    sender.drain_outputs()
    assert sender.stats()["pending_commits"] == 1
    sender.commit_resumable_outputs([OmniChunkCommit("r", [1], request_finished=True)])
    sender.drain_outputs()
    assert stage.claim(0)["codes"]["audio"].tolist() == [1, 11]


def test_bounded_shutdown_drain_does_not_wait_for_unmaterialized_output(start):
    stage = start()
    sender = stage.sender
    sender.register_request(_request())
    sender.reserve_outputs(["r"])
    sender.request_terminal({"r"})
    with pytest.raises(TimeoutError, match="timed out"):
        sender.drain_outputs(timeout=0.01)
    assert sender.fault() is None
    sender.close()
    stage.threads[1].join(3)
    assert not stage.threads[1].is_alive()
    assert not sender.stats()["reserved"]


def test_shutdown_fences_sender_during_blocked_receive_tensor(start, monkeypatch):
    stage = start(streaming=False, mode="generation")
    endpoint, sender = stage.endpoint, stage.sender
    endpoint.register("r", "s", inline=stage.rust.encode_payload({"codes": {"audio": torch.tensor([7])}}))
    sender.register_request(_request())
    sender.drain_outputs(timeout=2)
    entered, released = threading.Event(), threading.Event()
    original = torch.Tensor.tolist

    def blocked(tensor):
        entered.set()
        assert released.wait(5)
        return original(tensor)

    monkeypatch.setattr(torch.Tensor, "tolist", blocked)
    stage.expect_fault = True
    with ThreadPoolExecutor(max_workers=3) as pool:
        handoff = pool.submit(endpoint.full_inputs)
        try:
            assert entered.wait(5)
            sender.reserve_outputs(["r"])
            terminal = pool.submit(sender.request_terminal, {"r"})
            with pytest.raises(TimeoutError, match="timed out"):
                sender.drain_outputs(timeout=0.02)
            assert pool.submit(endpoint.close, 0.02).result(timeout=0.5) == "quarantined"
            pool.submit(sender.close).result(timeout=0.5)
            stage.threads[1].join(0.5)
            assert not stage.threads[1].is_alive()
        finally:
            released.set()
        assert handoff.result(timeout=2) is None
        try:
            terminal.result(timeout=2)
        except RuntimeError as error:
            assert "closed" in str(error)


@pytest.mark.parametrize("explicit", [True, False])
def test_terminal_claim_prevents_new_segment_until_retire(start, monkeypatch, explicit):
    stage = start(codec_chunk_frames=2)
    sender = stage.sender
    sender.register_request(_request(resumable=True, segment_generation=3))
    sender.drain_outputs()
    entered, released = threading.Event(), threading.Event()
    original = torch.Tensor.numpy

    def blocked(*args, **kwargs):
        if threading.current_thread() is stage.threads[1]:
            entered.set()
            assert released.wait(5)
        return original(*args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "numpy", blocked)
    # A committed frame before EOF leaves a partial codec tail so the
    # terminal carries a real tensor through the codec even in resumable mode.
    _publish(sender, _output([_frame(8)]))
    sender.commit_resumable_outputs([OmniChunkCommit("r", [8], request_finished=explicit)])
    if not explicit:
        sender.request_terminal({"r"})
    try:
        assert entered.wait(5)
        with pytest.raises(RuntimeError, match="terminal"):
            sender.register_request(_request(resumable=True, segment_generation=4))
        assert sender.reserve_outputs(["r"]) == 0
    finally:
        released.set()
    sender.drain_outputs()
    assert stage.claim(0)["meta"]["finished"]
    assert not sender.stats()["active"]


def test_admission_budget_tracks_pump_progress_across_separate_commits(start, monkeypatch):
    stage = start(capacity=1, delivery_timeout_s=0.2)
    sender = stage.sender
    sender.register_request(_request(resumable=True))
    sender.register_request(_request("b", "other", resumable=True))
    sender.register_request(_request("later", "next"))
    _publish(sender, _output([_frame(1), _frame(2)], ids=["r", "b"]))
    sender.drain_outputs()
    entered = threading.Event()
    original = torch.cat
    count = 0

    def slow(*args, **kwargs):
        nonlocal count
        if threading.current_thread() is stage.threads[1] and count < 2:
            count += 1
            entered.set()
            # Two healthy steps can together exceed a single queue budget
            # (5 s shutdown grace + 0.2 s delivery) while each makes progress.
            time.sleep(2.85)
        return original(*args, **kwargs)

    monkeypatch.setattr(torch, "cat", slow)
    sender.commit_resumable_outputs([OmniChunkCommit("r", [1]), OmniChunkCommit("b", [2])])
    assert entered.wait(5)
    _publish(sender, _output([_frame(3)], ids=["later"]))
    _publish(sender, _output([_frame(4)], ids=["later"]))
    sender.drain_outputs()
    assert count == 2 and not sender.fault()
    assert stage.claim(1, "next")["codes"]["audio"].tolist() == [3, 4, 13, 14]


def test_only_supported_payload_hooks_and_single_materializer(start):
    from vllm_omni.model_executor.stage_input_processors import qwen3_omni

    for edge in ("thinker2talker", "talker2code2wav"):
        for path in ("async_chunk", "full_payload"):
            hook = getattr(qwen3_omni, f"{edge}_{path}")
            assert not getattr(hook, "_requires_full_token_history", False)

    stage = start()
    for axis in ("tensor_parallel_size", "pipeline_parallel_size"):
        config = SimpleNamespace(parallel_config=SimpleNamespace(**{axis: 2}))
        with pytest.raises(ValueError, match="materializing rank"):
            stage.rust.Producer(
                stage.endpoint, config, stage.config, stage.extra, MODULE + "talker2code2wav_async_chunk"
            )


@pytest.mark.parametrize("malformed", [True, False])
@pytest.mark.parametrize("late", [True, False])
def test_replaced_receiver_fences_late_and_undrained_producer_signals(start, malformed, late):
    stage = start(streaming=False)
    sender = stage.sender
    sender.register_request(_request(additional_information={"omni_return_stage_payload": True}))
    token = sender.reserve_outputs(["r"])
    sender.request_terminal({"r"})
    payload = {"codes.audio": "bad"} if malformed else _frame(42)
    output = _output([payload], tokens=[[42]])
    wakes = []
    stage.endpoint.set_sink(lambda: wakes.append(1))

    def replace():
        marker = stage.rust.encode_payload({"meta": {"finished": True, "skip_generation": True}})
        stage.endpoint.register("r", "replacement", inline=marker)
        assert "r" in stage.endpoint.full_inputs()
        stage.endpoint.drain()

    if late:
        replace()
    before = len(wakes)
    sender.publish_output(output, token)
    sender.drain_outputs()
    if not late:
        assert len(wakes) > before
        replace()
    assert stage.endpoint.stream("r")[0] == "replacement"
    assert not sender.drain_stage_payloads()
    assert not sender.drain_failures()
    if late:
        assert len(wakes) == before
    assert sender.request_terminal({"r"}) == 1
    sender.drain_outputs()
    assert stage.claim(0, "replacement")["meta"]["skip_generation"]
    stage.claim(0, missing=True)


def test_undrained_inline_signal_stays_revoked_after_successor_retires(start):
    stage = start(streaming=False)
    sender = stage.sender
    sender.register_request(_request(additional_information={"omni_return_stage_payload": True}))
    _publish(sender, _output([_frame(42)], tokens=[[42]]))
    sender.request_terminal({"r"})
    sender.drain_outputs()
    stage.endpoint.register("r", "replacement")
    sender.abort_requests({"r"})
    assert stage.endpoint.epoch("r") is None
    assert not sender.drain_stage_payloads()


@pytest.mark.parametrize("atomic", [False, True], ids=["locked", "atomic"])
def test_producer_start_and_close_have_one_cleanup_owner(atomic):
    native = pytest.importorskip("_omni_shm")
    model = SimpleNamespace(stage_id=2, async_chunk=True, worker_type="generation", model_stage="code2wav")
    with ThreadPoolExecutor(max_workers=1) as executor:
        for i in range(24):
            extra = {"wakeup_scope": uuid.uuid4().hex, "atomic_chunk_shm": atomic}
            endpoint = native.Endpoint(2, "generation", True, extra, 8)
            producer = native.Producer(endpoint, SimpleNamespace(), model, extra, None)
            producer.register_request(_request())
            producer.reserve_outputs(["r"])
            barrier = threading.Barrier(2)

            def pump(sender=producer, gate=barrier):
                gate.wait(2)
                sender.run()

            if i == 0:
                producer.close()
            future = executor.submit(pump)
            try:
                barrier.wait(2)
                if i == 1:
                    _wait(lambda: producer.stats()["running"] == 1)
                    with pytest.raises(RuntimeError, match="already started"):
                        producer.run()
            finally:
                producer.close()
                future.result(timeout=2)
                producer.close()
                assert endpoint.close() == "clean"
            stats = producer.stats()
            assert stats["closed"] == 1 and stats["running"] == 0
            assert stats["active"] == stats["reserved"] == 0

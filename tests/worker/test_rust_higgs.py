# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Higgs de-delay parity and live row-wise delivery through real SHM."""

import threading
import time
import uuid
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from tests.worker.test_rust_audio_codecs import _codec, _configuration, _hook, _manager, _request_info
from tests.worker.test_rust_producer import _output, _publish, _request, _wait
from tests.worker.test_rust_qwen3_tts import _equal
from vllm_omni.config.pipeline_registry import resolve_pipeline_config
from vllm_omni.config.stage_config import _select_processor_funcs
from vllm_omni.data_entry_keys import to_dict

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
V3 = "higgs_multimodal_qwen3"
V2 = "higgs_audio_v2"
FAST = {"codec_chunk_frames": 1, "codec_left_context_frames": 0, "codec_right_holdback_frames": 0}


@pytest.fixture
def native(monkeypatch):
    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", "rust_full")
    return pytest.importorskip("_omni_shm")


def _frames(count, base=0):
    return (torch.arange(count * 8, dtype=torch.int32).reshape(-1, 8) + base) % 1024


def _packets(value):
    return () if value is None else value if isinstance(value, tuple) else (value,)


def _compare(native, key, settings, calls):
    manager = _manager(settings)
    request = _request_info()
    builder, reference = _codec(native, key, settings)
    index = 0
    for matrix, finished in calls:
        output = None if matrix is None else {"codes": {"audio": matrix}}
        expected = [to_dict(item) for item in _packets(reference(manager, output, request, finished))]
        actual = _packets(builder.build(output, request, finished, index))
        assert len(actual) == len(expected)
        for packet, want in zip(actual, expected, strict=True):
            _equal(packet, want)
            assert native.encode_payload(packet) == native.encode_payload(want)
        if key == V3:
            assert (builder.emitted_frames("s") or 0) == getattr(manager, "higgs_v3_emitted_frames", {}).get("s", 0)
        index += len(actual)
    return index


@pytest.mark.parametrize("count", [0, 1, 7, 8, 9, 13, 19, 88])
@pytest.mark.parametrize(
    "settings",
    [
        {},
        FAST,
        {
            "codec_chunk_frames": 5,
            "initial_codec_chunk_frames": 2,
            "codec_left_context_frames": 3,
            "codec_right_holdback_frames": 2,
        },
    ],
)
@pytest.mark.parametrize("flush", [True, False])
def test_v3_multirow_and_standalone_flush_match_reference(native, count, settings, flush):
    matrix = _frames(count)
    calls = [(matrix, not flush)]
    if flush:
        calls.append((None, True))
    _compare(native, V3, settings, calls)


@pytest.mark.parametrize("code", [-1, 1024, 1444])
@pytest.mark.parametrize("where", [0, 2, 9, 33])
def test_v3_partial_vectors_cut_the_whole_tail_including_future_context(native, code, where):
    settings = {"codec_chunk_frames": 4, "codec_left_context_frames": 3, "codec_right_holdback_frames": 3}
    matrix = _frames(50)
    matrix[where + 4, 4] = code
    _compare(
        native,
        V3,
        settings,
        [(matrix[0], False), (matrix[1:11], False), (matrix[11:], False), (torch.empty(0, 8), True)],
    )


@pytest.mark.parametrize("length", [0, 1, 3, 7, 8, 9, 10, 15, 24, 70])
@pytest.mark.parametrize("chunk", [1, 4, 25])
def test_v2_short_sequences_clamp_edges_and_last_row_only(native, length, chunk):
    frames = _frames(length)
    if length >= 3:
        frames[2, 1] = 1300
    if length > 12:
        frames[10, 5] = -1
    calls = [(torch.stack((row * 0, row)) if i % 2 else row, False) for i, row in enumerate(frames)]
    calls.append((None, True))
    _compare(native, V2, {"codec_chunk_frames": chunk, "codec_left_context_frames": 2}, calls)


@pytest.mark.parametrize("count", [0, 3, 8, 19])
@pytest.mark.parametrize("flat", [False, True])
def test_v3_full_conditioning_and_actual_control_prompt(native, count, flat):
    matrix = _frames(count)
    if count > 8:
        matrix[8, 1] = 1024
    audio = matrix.flatten() if flat else matrix
    output = {"codes": {"audio": audio}}
    builder, reference = _codec(native, V3, {}, False)
    request = _request_info()
    _equal(builder.build(output, request, True, 0), reference(None, output, request))
    sources = [
        SimpleNamespace(finished=finished, outputs=[SimpleNamespace(multimodal_output=data)])
        for finished, data in [(True, output), (False, output), (True, {})]
    ]
    path = _select_processor_funcs(resolve_pipeline_config(V3).stages[1], False)[0]
    assert native.InputPolicy(path).transform(sources) == _hook(path)(sources)


@contextmanager
def _stage(native, atomic=True, **overrides):
    cfg = _configuration(V3, 0, True, {**FAST, **overrides}, scope=uuid.uuid4().hex, atomic=atomic)
    model = cfg.model_config
    extra = model.stage_connector_config["extra"]
    peer = native.ShmBackend(extra["wakeup_scope"], 1, atomic)
    endpoint = native.Endpoint(0, "ar", True, extra, 8)
    sender = native.Producer(endpoint, cfg, model, extra, model.custom_process_next_stage_input_func, 1)
    errors = []

    def run(pump):
        try:
            pump()
        except Exception as error:
            errors.append(error)

    pumps = [threading.Thread(target=run, args=(pump,)) for pump in (endpoint.run, sender.run)]
    for pump in pumps:
        pump.start()
    try:
        yield SimpleNamespace(sender=sender, endpoint=endpoint, worker=pumps[1], peer=peer, scope=extra["wakeup_scope"])
    finally:
        sender.close()
        pumps[1].join(5)
        status = endpoint.close()
        pumps[0].join(5)
        peer.close()
        assert all(not thread.is_alive() for thread in pumps)
        assert sender.stats()["active"] == sender.stats()["reserved"] == 0
        assert status == "clean" and not errors


def _send(stage, matrix, *, sibling=None, **kwargs):
    rows = [{"codes.audio": matrix}]
    ids = ["r"]
    if sibling is not None:
        rows.append({"codes.audio": sibling})
        ids.append("b")
    _publish(stage.sender, _output(rows, ids=ids, **kwargs))


def _claim(stage, index, stream="s"):
    status, data, error = stage.peer.claim(f"{stream}_0_{index}")
    assert status == "claimed", error
    return data


@pytest.mark.parametrize("atomic", [False, True])
@pytest.mark.parametrize("length", [0, 7, 8, 16, 49])
def test_live_grouped_indices_bytes_and_terminal(native, atomic, length):
    matrix = _frames(length)
    manager = _manager(FAST)
    request = _request_info()
    _, reference = _codec(native, V3, FAST)
    expected = list(_packets(reference(manager, {"codes": {"audio": matrix}}, request, False)))
    expected.extend(_packets(reference(manager, None, request, True)))
    with _stage(native, atomic) as stage:
        stage.sender.register_request(_request())
        _send(stage, matrix)
        stage.sender.request_terminal({"r"})
        stage.sender.drain_outputs()
        assert not stage.sender.drain_failures()
        assert stage.endpoint.counters()["sent"] == len(expected)
        assert stage.sender.stats()["reserved"] == 0
        for i, data in enumerate(expected):
            encoded = _claim(stage, i)
            assert encoded == native.encode_payload(to_dict(data))
            assert bool(native.decode_payload(encoded)["meta"]["finished"]) == (i + 1 == len(expected))


@pytest.mark.parametrize("data", [torch.ones(13, 7), torch.ones(1, 16, 8), torch.ones(15)])
def test_grouped_shape_failure_is_atomic_and_local(native, data):
    with _stage(native) as stage:
        stage.sender.register_request(_request())
        stage.sender.register_request(_request("b", "peer"))
        _send(stage, data, sibling=_frames(8))
        stage.sender.request_terminal({"r", "b"})
        stage.sender.drain_outputs()
        assert set(stage.sender.drain_failures()) == {"r"}
        assert stage.sender.stats()["request_errors"] == 1
        assert stage.peer.claim("s_0_0")[0] == "miss"
        assert not native.decode_payload(_claim(stage, 0, "peer"))["meta"]["finished"]
        assert native.decode_payload(_claim(stage, 1, "peer"))["meta"]["finished"]


@pytest.mark.parametrize("position", [0, 2, 4])
@pytest.mark.parametrize("operation", ["build", "encode", "delivery"])
def test_grouped_failure_keeps_prefix_and_fences_later_rows(native, monkeypatch, position, operation):
    with _stage(native) as stage:
        stage.sender.register_request(_request())
        stage.sender.register_request(_request("b", "peer"))
        if operation == "delivery":
            # An already published key must never be replaced.
            assert stage.peer.publish(1, f"s_0_{position}", b"occupied")[0] == "published"
        else:
            name = "tolist" if operation == "build" else "numpy"
            original = getattr(torch.Tensor, name)

            def injected(tensor, *args, **kwargs):
                count = 8 if operation == "build" else 64
                if threading.current_thread() is stage.worker and tensor.ndim == 1 and tensor.numel() == count:
                    expected = 8 * (position + 7 if operation == "build" else position)
                    if tensor.view(torch.int64)[0].item() == expected:
                        raise ValueError(f"injected {operation} failure")
                return original(tensor, *args, **kwargs)

            monkeypatch.setattr(torch.Tensor, name, injected)
        _send(stage, _frames(12), sibling=_frames(8, 500))
        stage.sender.request_terminal({"r", "b"})
        stage.sender.drain_outputs()
        assert set(stage.sender.drain_failures()) == {"r"}
        assert not stage.sender.drain_failures()
        assert stage.sender.stats()["request_errors"] == 1
        for index in range(position):
            assert not native.decode_payload(_claim(stage, index))["meta"]["finished"]
        if operation == "delivery":
            assert _claim(stage, position) == b"occupied"
        for index in range(position, 6):
            assert stage.peer.claim(f"s_0_{index}")[0] == "miss"
        assert not native.decode_payload(_claim(stage, 0, "peer"))["meta"]["finished"]
        assert native.decode_payload(_claim(stage, 1, "peer"))["meta"]["finished"]


def _hold_row(monkeypatch, stage, index):
    entered = threading.Event()
    release = threading.Event()
    original = torch.Tensor.tolist

    def blocked(tensor, *args, **kwargs):
        if threading.current_thread() is stage.worker and tensor.ndim == 1 and tensor.numel() == 8:
            if tensor[0].item() == 8 * index:
                entered.set()
                assert release.wait(6)
        return original(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "tolist", blocked)
    return entered, release


def test_short_sibling_delivered_before_long_tail_and_reservation_stays_charged(native, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    with _stage(native) as stage, ThreadPoolExecutor(max_workers=1) as pool:
        sender = stage.sender
        sender.register_request(_request())
        sender.register_request(_request("b", "peer"))
        entered, release = _hold_row(monkeypatch, stage, 8)
        _send(stage, _frames(14), sibling=_frames(8, 500))
        try:
            assert entered.wait(5)
            assert sender.stats()["reserved"] == 1 and sender.stats()["processing"] == 1
            future = pool.submit(sender.reserve_outputs, ["b"])
            _wait(lambda: sender.stats()["waiters"] == 1)
            assert not future.done()
            assert native.decode_payload(_claim(stage, 0, "peer"))["codes"]["audio"][0] == 500
            assert native.decode_payload(_claim(stage, 0))["codes"]["audio"][0] == 0
            assert stage.peer.claim("s_0_1")[0] == "miss"
        finally:
            release.set()
        token = future.result(timeout=5)
        sender.publish_output(_output([{"codes.audio": _frames(1, 600)}], ids=["b"]), token)
        sender.drain_outputs()
        assert sender.stats()["reserved"] == 0
        assert stage.endpoint.counters()["sent"] == 9
        assert not sender.drain_failures()


@pytest.mark.parametrize("action", ["abort", "replace", "close"])
def test_inflight_group_fences_late_rows_and_releases_reservations(native, monkeypatch, action):
    with _stage(native) as stage:
        sender = stage.sender
        sender.register_request(_request())
        entered, release = _hold_row(monkeypatch, stage, 8)
        _send(stage, _frames(18))
        try:
            assert entered.wait(5)
            assert sender.stats()["reserved"] == 1
            if action == "abort":
                sender.abort_requests({"r"})
                with pytest.raises(RuntimeError, match="cancelled|live admission"):
                    sender.register_request(_request())
            elif action == "replace":
                sender.register_request(_request("r", "fresh"))
            else:
                sender.close()
        finally:
            release.set()
        if action == "close":
            stage.worker.join(5)
            assert not stage.worker.is_alive()
        else:
            sender.drain_outputs()
            assert not sender.drain_failures()
        assert sender.stats()["reserved"] == 0
        assert stage.peer.claim("s_0_1")[0] == "miss"
        if action != "close":
            stream = "s" if action == "abort" else "fresh"
            if action == "abort":
                _claim(stage, 0)
                sender.register_request(_request())
            _send(stage, _frames(8, 600))
            sender.request_terminal({"r"})
            sender.drain_outputs()
            packet = native.decode_payload(_claim(stage, 0, stream))
            assert packet["codes"]["audio"].tolist() == [600 + 9 * i for i in range(8)]
            assert native.decode_payload(_claim(stage, 1, stream))["meta"]["finished"]
            assert not sender.drain_failures()


@pytest.mark.parametrize("where", ["before", "between", "buffered"])
def test_materializer_deadline_never_renews_between_packets(native, monkeypatch, where):
    with _stage(native, delivery_timeout_s=0.35) as stage:
        sender = stage.sender
        sender.register_request(_request())
        if where == "between":
            original = torch.Tensor.numpy

            def slow(tensor, *args, **kwargs):
                if threading.current_thread() is stage.worker and tensor.numel() == 64:
                    # Each encoder fits the entire budget alone, but the
                    # second packet is too late for the original cohort.
                    time.sleep(0.22)
                return original(tensor, *args, **kwargs)

            monkeypatch.setattr(torch.Tensor, "numpy", slow)
            _send(stage, _frames(10))
        else:
            entered, release = _hold_row(monkeypatch, stage, 0)
            _send(stage, _frames(1 if where == "buffered" else 8))
            try:
                assert entered.wait(5)
                time.sleep(0.45)
            finally:
                release.set()
        sender.request_terminal({"r"})
        sender.drain_outputs()
        failed = sender.drain_failures()
        assert set(failed) == {"r"} and "expired" in failed["r"][1].lower()
        assert sender.stats()["request_errors"] == 1 and sender.stats()["reserved"] == 0
        expected = int(where == "between")
        assert stage.endpoint.counters()["sent"] == expected
        if expected:
            _claim(stage, 0)
        assert stage.peer.claim(f"s_0_{expected}")[0] == "miss"
        assert sender.fault() is None


def test_grouped_perf_metadata_is_attached_only_once_and_history_stop_is_sticky(native):
    with _stage(native) as stage:
        sender = stage.sender
        sender.register_request(_request(sampling_params=SimpleNamespace(stop_token_ids=[42])))
        _send(stage, _frames(11), tokens=[[42]], _duplex_perf_chunks={"r": (10, 9)})
        _send(stage, _frames(10, 100))
        sender.request_terminal({"r"})
        sender.drain_outputs()
        assert stage.endpoint.counters()["sent"] == 5
        packets = [native.decode_payload(_claim(stage, i)) for i in range(5)]
        assert packets[0]["meta"]["duplex_perf_chunk"] == [10, 9]
        assert not any("duplex_perf_chunk" in p["meta"] for p in packets[1:])
        assert packets[-1]["meta"]["finished"]


@pytest.mark.parametrize("count", [8, 9])
@pytest.mark.parametrize("structured", [False, True])
def test_grouped_rejects_unsupported_segment_and_single_inline_slot(native, count, structured):
    with _stage(native) as stage:
        sender = stage.sender
        with pytest.raises(ValueError, match="resumable"):
            sender.register_request(_request(resumable=True))
        info: object = {"omni_return_stage_payload": True}
        if structured:
            info = SimpleNamespace(entries={"omni_return_stage_payload": SimpleNamespace(scalar_data=True)})
        with pytest.raises(ValueError, match="inline"):
            sender.register_request(_request(additional_information=info))
        assert sender.stats()["active"] == stage.endpoint.counters()["active"] == 0
        assert sender.reserve_outputs(["r"]) == 0
        assert not sender.drain_stage_payloads()

        # Even single-row invocations produce multiple outputs across the
        # stream. Admission failure leaves this ID free for ordered delivery.
        sender.register_request(_request())
        for i in range(count):
            _send(stage, _frames(1, i * 8))
        sender.request_terminal({"r"})
        sender.drain_outputs()
        assert not sender.drain_failures() and not sender.drain_stage_payloads()
        assert stage.endpoint.counters()["sent"] == count - 7 + 1
        for i in range(count - 7):
            packet = native.decode_payload(_claim(stage, i))
            assert packet["codes"]["audio"].tolist() == [i * 8 + q * 9 for q in range(8)]
            assert not packet["meta"]["finished"]
        assert native.decode_payload(_claim(stage, count - 7))["meta"]["finished"]


@pytest.mark.parametrize("key,streaming", [(V2, True), (V3, True), (V3, False)])
@pytest.mark.parametrize("atomic", [False, True])
def test_real_higgs_profiles_use_native_scheduling_and_delivery(native, key, streaming, atomic, monkeypatch):
    from contextlib import ExitStack

    from tests.worker.test_rust_full import _plane
    from vllm_omni.core.sched.output import OmniChunkRecvHandle

    scope = uuid.uuid4().hex
    configs = [_configuration(key, i, streaming, FAST, scope=scope, atomic=atomic) for i in (0, 1)]
    profile = resolve_pipeline_config(key)
    native.check_topology(
        [
            native.StageRoute(
                i,
                c.model_config.model_stage,
                c.model_config.worker_type,
                streaming,
                c.model_config.custom_process_next_stage_input_func,
            )
            for i, c in enumerate(configs)
        ],
        [list(s.input_sources) for s in profile.stages],
        [_select_processor_funcs(s, streaming)[0] for s in profile.stages],
    )
    matrix = _frames(14 if key == V2 else 12)
    _, reference = _codec(native, key, FAST, streaming)
    request = _request_info()
    manager = _manager(FAST)
    if streaming:
        expected: list[torch.Tensor] = []
        for item in matrix if key == V2 else [matrix]:
            packet = reference(manager, {"codes": {"audio": item}}, request, False)
            expected.extend(to_dict(p)["codes"]["audio"] for p in _packets(packet))
    else:
        expected = [reference(manager, {"codes": {"audio": matrix}}, request)["codes"]["audio"]]
    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_TRIPWIRES", "1")
    with ExitStack() as stack:
        sender, receiver = (_plane(config, stack) for config in configs)
        receiver.register_receivers([OmniChunkRecvHandle("r", "s")])
        sender.register_request(_request())
        for codes in matrix if key == V2 else matrix.split(4) if not streaming else [matrix]:
            output = _output([{"codes.audio": codes}])
            sender.reserve_output(output)
            sender.publish_output(output)
        sender.request_terminal({"r"})
        sender.drain_outputs()
        assert not sender.get_omni_connector_output().permanent_send_failures
        assert sender.coverage()["execution"]["outbound"]["sent"] == len(expected) + int(streaming)
        for i, audio in enumerate(expected, start=1):
            _wait(lambda: receiver.coverage()["endpoint"]["received"] == i)
            if not streaming:
                assert receiver.recv_full_payload_inputs(None)
            signals = receiver.get_omni_connector_output()
            assert not signals.permanent_recv_failures
            assert signals.request_metadata["r"].prompt_token_ids == tuple(audio.tolist())
            assert torch.equal(receiver.pop_local_stage_payload("r")["codes"]["audio"], audio)
        if streaming:
            _wait(lambda: receiver.coverage()["endpoint"]["received"] == len(expected) + 1)
            assert receiver.get_omni_connector_output().chunk_finished_req_ids == {"r"}
        assert not any(sender.coverage()["tripwires"]["counts"].values())
        assert not any(receiver.coverage()["tripwires"]["counts"].values())
        receiver.abort_requests({"r"})

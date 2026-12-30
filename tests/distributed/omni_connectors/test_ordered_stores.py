# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Ordered Rust transports, against controllable vendor ABIs."""

import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from tests.distributed.omni_connectors.test_native_stores import _SDK, MC, YR, _blocked
from vllm_omni.distributed.omni_connectors.utils.serialization import OmniSerde

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
SHM = "SharedMemoryConnector"


def _eventually(check):
    end = time.monotonic() + 5
    while not check():
        assert time.monotonic() < end, "ordered link did not progress"
        time.sleep(0.002)


def _edge(source, name, **extra):
    return {"source": source, "target": source + 1, "name": name, "extra": extra}


def _send(endpoint, key="r", data=b"frame", stage=0):
    epoch = endpoint.activate(key, key)
    return endpoint.deliver([(key, epoch, f"{key}_{stage}_0", data, None)])


@pytest.fixture
def native(monkeypatch):
    module = pytest.importorskip("_omni_shm")
    assert module.RUNTIME_PROVIDER_API_VERSION == 1
    for name in ("serialize", "deserialize"):
        monkeypatch.setattr(OmniSerde, name, _blocked)
    return module


@pytest.fixture
def setup(native, monkeypatch):
    mc, yr = _SDK(), _SDK()
    mc.install(monkeypatch, MC)
    yr.install(monkeypatch, YR)
    scope = uuid.uuid4().hex
    owned = []

    def start(
        stage, *, rx=None, tx=None, failure=False, streaming=True, scope=scope, input_wait_timeout_s=0.0, **options
    ):
        links = {}
        if rx is not None:
            links["inbound"] = rx
        if tx is not None:
            links["outbound"] = tx
        extra = {"wakeup_scope": scope, "runtime_links": links, "rust_recv_slots": 4, **options}
        endpoint = native.Endpoint(
            stage,
            "generation" if stage == 2 else "ar",
            streaming,
            extra,
            4,
            input_wait_timeout_s=input_wait_timeout_s,
        )
        errors = []

        def run():
            try:
                endpoint.run()
            except RuntimeError as exc:
                errors.append(str(exc))

        worker = threading.Thread(target=run)
        worker.start()
        owned.append((endpoint, worker, errors, failure))
        return endpoint, errors

    yield start, mc, yr
    mc.resume.set()
    yr.resume.set()
    for endpoint, worker, errors, failure in reversed(owned):
        status = endpoint.close(3)
        worker.join(3)
        assert not worker.is_alive()
        assert status == ("quarantined" if failure else "clean")
        for report in endpoint.providers().values():
            if report["name"] != SHM:
                assert report["stopped"] and not report["queued"] and not report["in_flight"]
        if not failure:
            assert not errors


@pytest.mark.parametrize("incoming,outgoing", [(MC, YR), (YR, MC), (MC, SHM), (SHM, YR)])
def test_talker_uses_one_runtime_for_both_providers(setup, native, incoming, outgoing):
    start, _, _ = setup
    inbound = _edge(0, incoming, **({"atomic_chunk_shm": True} if incoming == SHM else {}))
    outbound = _edge(1, outgoing, **({"atomic_chunk_shm": True} if outgoing == SHM else {}))
    tx, _ = start(0, tx=inbound)
    talker, _ = start(1, rx=inbound, tx=outbound)
    decoder, _ = start(2, rx=outbound)
    epoch = talker.register("r", "r", 2)
    decoder.register("r", "r")
    if incoming != SHM:
        _eventually(lambda: talker.providers()["inbound"]["misses"] > 0)
    data = torch.arange(16, dtype=torch.bfloat16).reshape(4, 4)
    raw = native.encode_payload({"feature": data, "meta": {"finished": True}})
    assert _send(tx, data=raw) == [("delivered", None)]
    _eventually(lambda: talker.peek("r") is not None)
    assert torch.equal(talker.pop("r")["feature"], data)
    assert epoch == talker.activate("r", "r")
    audio = native.encode_payload({"codes": {"audio": [3, 4]}, "meta": {"finished": True}})
    assert _send(talker, data=audio, stage=1) == [("delivered", None)]
    _eventually(lambda: decoder.peek("r") is not None)
    assert decoder.pop("r")["codes"]["audio"] == [3, 4]
    assert talker.counters()["sequence"] == 2
    assert talker.counters()["decoded"] == talker.counters()["sent"] == 1
    for side, name in (("inbound", incoming), ("outbound", outgoing)):
        edge = talker.providers()[side]
        assert edge["name"] == name and edge["atomic"] == (name == SHM)
        if name != SHM:
            assert edge["successes"] == 1 and not edge["failure"]


@pytest.mark.parametrize("name", [MC, YR])
def test_full_inputs_once_and_invalid_frame_failure_without_reprobe(setup, native, name):
    start, _, _ = setup
    spec = _edge(1, name)
    tx, _ = start(1, tx=spec, streaming=False)
    rx, _ = start(2, rx=spec, streaming=False)
    payload = {"codes": {"audio": [10, 11]}}
    data = native.encode_payload({"engine_inputs": payload})
    assert _send(tx, data=data, stage=1) == [("delivered", None)]
    assert _send(tx, key="bad", data=b"\xc1", stage=1) == [("delivered", None)]
    rx.register("r", "r")
    rx.register("bad", "bad", 13)
    _eventually(lambda: rx.counters()["received"] == rx.counters()["recv_errors"] == 1)
    assert rx.drain()[4]["bad"][0] == 13
    assert rx.peek("r") is None and set(rx.full_inputs()) == {"r"}
    assert rx.full_inputs() is None and rx.pop("r") == payload
    assert rx.providers()["inbound"]["sdk_calls"] == 2


@pytest.mark.parametrize("name", [MC, YR])
def test_store_keys_are_bounded_and_deployment_scoped(setup, name):
    start, mc, yr = setup
    sdk = mc if name == MC else yr
    left, _ = start(0, tx=_edge(0, name))
    right, _ = start(0, tx=_edge(0, name), scope=uuid.uuid4().hex)
    for tx in (left, right):
        assert _send(tx, key="长" * 900) == [("delivered", None)]
    keys = list(sdk.data)
    assert len(keys) == 2
    assert all(k.isascii() and len(k) < 100 for k in keys)


@pytest.mark.parametrize(
    "name,stage,key,expected",
    [
        (MC, 0, "r", "omni_70b6e8316418bd12466de3496b54afb04fad73dfd5438b19f371881edb0454f6@0_1"),
        (YR, 1, "branch", "omni_e6108c69f7241a37da0d9ec9b5a49465f761d257fac6511ec2b35b860403a5ba:1_2"),
    ],
)
def test_ordered_store_key_matches_original_wire(setup, name, stage, key, expected):
    start, mc, yr = setup
    endpoint, _ = start(stage, tx=_edge(stage, name), scope="0123456789abcdef0123456789abcdef")
    assert _send(endpoint, key=key, stage=stage) == [("delivered", None)]
    assert list((mc if name == MC else yr).data) == [expected]


def test_legacy_key_probe_has_zero_sdk_wait(setup, monkeypatch):
    start, _, _ = setup
    legacy = _SDK()
    legacy.install(monkeypatch, YR, modern=False)
    endpoint, _ = start(1, rx=_edge(0, YR, get_sub_timeout_ms=4000))
    epoch = endpoint.register("r", "r")
    _eventually(lambda: len(legacy.reads) >= 2)
    assert endpoint.cancel("r", epoch)
    assert all(args[1:] == (False, 0) for args in legacy.reads)


def test_lane_clients_are_independent_and_owned_by_registered_threads(setup, monkeypatch):
    start, mc, _ = setup
    owners = []

    class Client(_SDK):
        def __init__(self):
            super().__init__()
            self.pin = mc.pin
            self.owner = threading.current_thread()
            assert not self.owner.daemon
            owners.append(self)

        def get(self, key):
            assert threading.current_thread() is self.owner
            return super().get(key)

        def put(self, *args):
            assert threading.current_thread() is self.owner
            return super().put(*args)

        def close(self):
            assert threading.current_thread() is self.owner
            super().close()

    monkeypatch.setattr(sys.modules["mooncake.store"], "MooncakeDistributedStore", Client)
    endpoint, _ = start(1, rx=_edge(0, MC), tx=_edge(1, MC))
    read, write = owners
    read.block_read = True
    try:
        epoch = endpoint.register("a", "a")
        assert read.entered.wait(2)
        assert _send(endpoint, "other", stage=1) == [("delivered", None)]
        assert len(write.writes) == 1
        assert endpoint.cancel("a", epoch)
        _eventually(lambda: endpoint.providers()["inbound"]["abandoned"] == 1)
        assert endpoint.providers()["inbound"]["in_flight"] == 1
        assert len(read.reads) == 1
    finally:
        read.resume.set()
    assert endpoint.close(2) == "clean"
    assert all(client.closed == 1 and not client.owner.is_alive() for client in owners)


def test_cancel_waiting_probe_without_starting_sdk(setup):
    start, mc, _ = setup
    mc.block_read = True
    endpoint, _ = start(1, rx=_edge(0, MC))
    first = endpoint.register("first", "first")
    assert mc.entered.wait(2)
    second = endpoint.register("second", "second")
    _eventually(lambda: endpoint.providers()["inbound"]["queued"] == 1)
    assert endpoint.cancel("second", second)
    _eventually(lambda: endpoint.providers()["inbound"]["queued"] == 0)
    assert endpoint.cancel("first", first)
    mc.resume.set()
    _eventually(lambda: endpoint.providers()["inbound"]["in_flight"] == 0)
    assert len(mc.reads) == 1


@pytest.fixture
def stalled_before_grant(setup, monkeypatch):
    start, mc, _ = setup
    entered, resume = threading.Event(), threading.Event()
    current: list[Any] = []

    def before_grant():
        # The host checks interpreter liveness after popping its ticket
        # and before granting I/O. Stall only in this precise interval.
        if current and current[0].providers()["outbound"]["in_flight"]:
            entered.set()
            assert resume.wait(5)
        return True

    monkeypatch.setattr(threading, "main_thread", lambda: SimpleNamespace(is_alive=before_grant))
    endpoint, _ = start(
        0,
        tx=_edge(0, MC),
        rust_send_slots=1,
        max_send_retries=0,
        delivery_timeout_s=2.0,
    )
    current.append(endpoint)
    try:
        yield endpoint, mc, entered, resume
    finally:
        resume.set()


@pytest.mark.parametrize("action", ["expire", "cancel", "stop"])
def test_popped_but_undispatched_write_cannot_publish_or_quarantine(stalled_before_grant, action):
    endpoint, mc, entered, resume = stalled_before_grant
    with ThreadPoolExecutor(2) as pool:
        epoch = endpoint.activate("r", "r")
        deadline = time.monotonic() + 0.25 if action == "expire" else None
        first = pool.submit(endpoint.deliver, [("r", epoch, "r_0_0", b"frame", deadline)])
        try:
            assert entered.wait(2)
            if action == "cancel":
                assert endpoint.cancel("r", endpoint.epoch("r"))
            if action == "stop":
                closing = pool.submit(endpoint.close, 2)
            outcome = first.result(timeout=1)
            if action == "expire":
                assert outcome[0][0] == "failed" and "expired" in outcome[0][1]
                assert MC in outcome[0][1] and "SHM" not in outcome[0][1]
            else:
                assert outcome[0][0] == "skipped"
            _eventually(lambda: endpoint.providers()["outbound"]["abandoned"] == 1)
            assert endpoint.providers()["outbound"]["in_flight"] == 1
            if action != "stop":
                sibling = pool.submit(_send, endpoint, "sibling")
                _eventually(lambda: endpoint.counters()["submitted"] == 2)
                # A popped, revoked ticket still owns the only slot. A
                # waiting sibling has made no SDK attempts and must retain
                # its first attempt even with an explicit zero retry limit.
                with pytest.raises(TimeoutError):
                    sibling.result(timeout=0.075)
            assert not mc.writes and not endpoint.counters()["quarantined"]
        finally:
            resume.set()
        if action == "stop":
            assert closing.result(timeout=3) == "clean" and not mc.writes
        else:
            assert sibling.result(timeout=2) == [("delivered", None)]
            assert len(mc.writes) == endpoint.providers()["outbound"]["sdk_calls"] == 1


def test_batch_preserves_sibling_deadline_and_attempt_while_revoked_host_still_owns_slot(stalled_before_grant):
    endpoint, mc, entered, resume = stalled_before_grant
    a, b = (endpoint.activate(k, k) for k in ("a", "b"))
    now = time.monotonic()
    batch = [("a", a, "a_0_0", b"first", now + 0.25), ("b", b, "b_0_0", b"second", now + 2)]
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(endpoint.deliver, batch)
        try:
            assert entered.wait(2)
            _eventually(lambda: endpoint.providers()["outbound"]["abandoned"] == 1)
            _eventually(lambda: endpoint.counters()["submitted"] == 2)
            with pytest.raises(TimeoutError):
                future.result(timeout=0.075)
            assert not mc.writes
        finally:
            resume.set()
        first, second = future.result(timeout=2)
    assert first[0] == "failed" and "expired" in first[1]
    assert second == ("delivered", None)
    assert [value for _, value in mc.writes] == [b"second"]
    assert endpoint.providers()["outbound"]["sdk_calls"] == 1


def test_expired_write_holds_ticket_until_real_completion(setup):
    start, mc, _ = setup
    mc.block_write = True
    endpoint, _ = start(0, tx=_edge(0, MC), delivery_timeout_s=0.15, failure=True)
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(_send, endpoint)
        try:
            assert mc.entered.wait(2)
            with pytest.raises(RuntimeError, match="quarantined"):
                future.result(timeout=1)
            assert endpoint.providers()["outbound"]["in_flight"] == 1
            assert endpoint.close(0.03) == "quarantined"
            assert mc.closed == 0
        finally:
            mc.resume.set()
    assert mc.done.wait(2)
    assert endpoint.counters()["sent"] == 0 and len(mc.writes) == 1


def test_close_cannot_join_its_own_callback(setup, monkeypatch):
    start, mc, _ = setup
    endpoint, _ = start(0, tx=_edge(0, MC))
    put = mc.put

    def callback(*args):
        with pytest.raises(RuntimeError, match="join itself"):
            endpoint.close(0.5)
        return put(*args)

    monkeypatch.setattr(mc, "put", callback)
    assert _send(endpoint) == [("delivered", None)]


def test_vendor_teardown_error_is_permanent_and_not_repeated(setup, monkeypatch):
    start, mc, _ = setup

    def fail_close():
        mc.closed += 1
        raise RuntimeError("deliberate close failure")

    monkeypatch.setattr(mc, "close", fail_close)
    endpoint, _ = start(0, tx=_edge(0, MC), failure=True)
    assert _send(endpoint) == [("delivered", None)]
    assert endpoint.close(2) == endpoint.close(2) == "quarantined"
    state = endpoint.providers()["outbound"]
    assert state["stopped"] and state["failed"]
    assert "deliberate close failure" in state["failure"]
    assert mc.closed == 1


def test_failed_sdk_fences_registration_while_receive_sink_is_parked(setup, native):
    start, mc, _ = setup
    endpoint, errors = start(2, rx=_edge(1, MC), streaming=False, failure=True)
    entered, resume = threading.Event(), threading.Event()

    def sink():
        entered.set()
        assert resume.wait(5)

    data = native.encode_payload({"codes": {"audio": [11]}})
    endpoint.register("done", "done", inline=data)
    assert set(endpoint.full_inputs()) == {"done"}
    endpoint.drain()
    endpoint.register("staged", "staged", inline=data)
    assert endpoint.full_inputs()
    endpoint.drain()
    endpoint.set_sink(sink)
    try:
        # A malformed fetched frame invokes the sink on the receive pump.
        tx, _ = start(1, tx=_edge(1, MC), streaming=False)
        assert _send(tx, key="bad", data=b"\xc1", stage=1) == [("delivered", None)]
        endpoint.register("bad", "bad")
        assert entered.wait(2)
        endpoint.register("queued", "queued", inline=data)
        mc.fail_reads = 1
        endpoint.register("fail", "fail")
        _eventually(lambda: endpoint.providers()["inbound"]["stopped"])
        for operation in (
            lambda: endpoint.activate("tx", "tx"),
            lambda: endpoint.register("late", "late", inline=data),
            lambda: endpoint.prewarmed("staged"),
            endpoint.full_inputs,
        ):
            with pytest.raises(RuntimeError, match="store SDK call failed"):
                operation()
        assert endpoint.epoch("late") is None and endpoint.epoch("tx") is None
        assert endpoint.pop("late") is None and endpoint.pop("queued") is None
        assert endpoint.pop("done") == {"codes": {"audio": [11]}}
    finally:
        resume.set()
    _eventually(lambda: bool(errors))
    assert "store SDK call failed" in errors[0]


@pytest.mark.parametrize("failing", ["inbound", "outbound"])
def test_sdk_failure_fences_active_peer_without_retiring_its_ticket(setup, failing):
    start, mc, yr = setup
    endpoint, errors = start(1, rx=_edge(0, YR), tx=_edge(1, MC), failure=True)
    sending = failing == "inbound"
    active = "outbound" if sending else "inbound"
    mc.block_write = sending
    yr.block_read = not sending
    mc.fail_put = not sending
    yr.fail_reads = int(sending)
    with ThreadPoolExecutor(1) as pool:
        try:
            if sending:
                future = pool.submit(_send, endpoint, "out", stage=1)
                assert mc.entered.wait(2)
                endpoint.register("in", "in")
            else:
                endpoint.register("in", "in")
                assert yr.entered.wait(2)
                future = pool.submit(_send, endpoint, "out", stage=1)
            with pytest.raises(RuntimeError, match="quarantined"):
                future.result(timeout=2)
            _eventually(lambda: bool(errors))
            assert "store SDK call failed" in errors[0]
            assert endpoint.providers()[active]["in_flight"] == 1
            assert endpoint.close(0.03) == "quarantined"
            assert endpoint.providers()[active]["stopped"] == 0
        finally:
            mc.resume.set()
            yr.resume.set()
    assert endpoint.close(2) == "quarantined"
    assert endpoint.counters()["received"] == endpoint.counters()["sent"] == 0
    assert not endpoint.providers()[active]["successes"]
    assert len(mc.writes) == len(yr.reads) == 1


def test_close_racing_submission_preserves_started_write(setup):
    start, mc, _ = setup
    mc.block_write = True
    endpoint, _ = start(0, tx=_edge(0, MC))
    with ThreadPoolExecutor(2) as pool:
        sending = pool.submit(_send, endpoint)
        try:
            assert mc.entered.wait(2)
            closing = pool.submit(endpoint.close, 2)
            _eventually(lambda: endpoint.counters()["closed"])
            with pytest.raises(RuntimeError, match="closed"):
                endpoint.activate("new", "new")
            assert not mc.closed and not closing.done()
        finally:
            mc.resume.set()
        assert sending.result(timeout=3) == [("delivered", None)]
        assert closing.result(timeout=3) == "clean"
    assert len(mc.writes) == mc.closed == 1


def test_host_failure_cleans_unclaimed_shm_publication(setup, native):
    start, mc, _ = setup
    scope = uuid.uuid4().hex
    endpoint, errors = start(1, rx=_edge(0, MC), tx=_edge(1, SHM, atomic_chunk_shm=True), failure=True, scope=scope)
    peer = native.ShmBackend(scope, 2, True)
    try:
        path = Path("/dev/shm", peer.name("r_1_0"))
        assert _send(endpoint, stage=1) == [("delivered", None)]
        assert path.exists()
        mc.fail_reads = 1
        endpoint.register("in", "in")
        _eventually(lambda: bool(errors))
        assert "store SDK call failed" in errors[0]
        assert endpoint.close() == "quarantined"
        assert not path.exists() and mc.closed == 1
    finally:
        peer.close()


def test_interrupted_launch_retains_stalled_initialization_and_reports_quarantine(setup, monkeypatch):
    start, mc, _ = setup
    original = threading.Thread.start
    entered, release = threading.Event(), threading.Event()
    stalled = []

    def block(*args):
        entered.set()
        assert release.wait(5)
        return 0

    def launch(thread):
        original(thread)
        if thread.name.startswith("omni-sdk-"):
            stalled.append(thread)
            assert entered.wait(2)
            raise KeyboardInterrupt("interrupted startup")

    monkeypatch.setattr(mc, "setup", block)
    monkeypatch.setattr(threading.Thread, "start", launch)
    try:
        began = time.monotonic()
        with pytest.raises(KeyboardInterrupt, match="interrupted startup") as exc:
            start(1, rx=_edge(0, MC))
        assert time.monotonic() - began < 3
        notes = getattr(exc.value, "__notes__", [getattr(exc.value, "rollback_warning", "")])
        assert any("quarantined" in note for note in notes)
        assert not mc.closed and stalled[0].is_alive()
        assert not mc.reads and not mc.writes
    finally:
        release.set()
        for thread in stalled:
            thread.join(3)
    assert mc.closed == 1 and not stalled[0].is_alive()


@pytest.mark.parametrize("failure", ["setup", "start", "host", "first-setup", "first-start"])
def test_init_failure_rolls_back_both_lanes(setup, monkeypatch, failure):
    start, mc, yr = setup
    started = []
    original = threading.Thread.start

    def launch(thread):
        if thread.name.startswith("omni-sdk-"):
            if failure == "first-start":
                raise RuntimeError("start failed")
            if thread.name.endswith("outbound"):
                if failure == "start":
                    raise RuntimeError("deliberate start error")
                if failure == "host":
                    assert mc.done.wait(2)
            started.append(thread)
        return original(thread)

    yr.fail_setup = failure == "setup"
    mc.fail_setup = failure == "first-setup"
    with monkeypatch.context() as patch:
        if failure == "host":
            patch.setattr(threading, "main_thread", lambda: SimpleNamespace(is_alive=lambda: False))
        patch.setattr(threading.Thread, "start", launch)
        with pytest.raises(RuntimeError):
            start(1, rx=_edge(0, MC), tx=_edge(1, YR))
    assert all(not lane.is_alive() for lane in started)
    assert mc.closed == int(failure != "first-start")
    mc.fail_setup = yr.fail_setup = False
    endpoint, _ = start(1, rx=_edge(0, MC), tx=_edge(1, YR))
    assert endpoint.close(1) == "clean"
    assert not mc.reads and not yr.writes


@pytest.mark.parametrize(
    "spec",
    [
        {},
        {"inbound": _edge(0, MC), "sideways": _edge(1, MC)},
        {"inbound": _edge(0, "unsupported")},
        {"inbound": _edge(0, MC, implementation="python")},
        {"inbound": _edge(0, MC, atomic_chunk_shm=True)},
        {"inbound": _edge(0, MC, wakeup_scope="wrong")},
        {"inbound": _edge(0, MC, role="sender")},
        {"inbound": _edge(0, MC, stage_id=0)},
        {"inbound": _edge(2, MC)},
        {"outbound": _edge(0, MC)},
        {"outbound": {**_edge(1, MC), "target": 3}},
        {"outbound": {**_edge(1, MC), "source": True}},
        {"inbound": _edge(0, MC), "outbound": _edge(2, YR)},
    ],
)
def test_bad_route_fails_before_vendor_startup(setup, native, spec):
    _, mc, yr = setup
    with pytest.raises((ValueError, TypeError)):
        native.Endpoint(1, "ar", True, {"wakeup_scope": "correct", "runtime_links": spec}, 1)
    assert not mc.setups and not yr.setups

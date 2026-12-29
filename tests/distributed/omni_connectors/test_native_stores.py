# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Store adapter contracts at the actual vendor API boundary."""

import gc
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import ModuleType, SimpleNamespace

import pytest
import torch

from vllm_omni.distributed.omni_connectors import ConnectorSpec, OmniConnectorFactory
from vllm_omni.distributed.omni_connectors.connectors.base import PermanentTransferError
from vllm_omni.distributed.omni_connectors.utils.serialization import OmniSerde

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
MC = "MooncakeStoreConnector"
YR = "YuanrongConnector"


@pytest.fixture(autouse=True)
def native(monkeypatch):
    module = pytest.importorskip("_omni_shm")
    monkeypatch.delenv("VLLM_OMNI_CONNECTOR_BACKEND", raising=False)
    return module


def _blocked(*args, **kwargs):
    pytest.fail("Rust store reached the reference provider or serializer")


def _endpoint(name, **options):
    return OmniConnectorFactory.create_connector(ConnectorSpec(name, {"implementation": "rust", **options}))


class _SDK:
    """A synchronous vendor client with controllable completion and faults."""

    def __init__(self):
        self.data = {}
        self.setups = []
        self.writes = []
        self.reads = []
        self.setup_rc = self.put_rc = 0
        self.initialized = self.closed = 0
        self.fail_reads = 0
        self.fail_setup = self.fail_put = False
        self.block_read = self.block_write = False
        self.entered, self.resume, self.done = threading.Event(), threading.Event(), threading.Event()
        self.write_mode = object()
        self.pin = object()

    def install(self, monkeypatch, name, modern=True):
        if name == MC:
            symbols = {
                "MooncakeDistributedStore": lambda: self,
                "ReplicateConfig": SimpleNamespace,
                "SoftPinAction": SimpleNamespace(ENABLE=self.pin),
            }
            primary, old = "mooncake.store", "mooncake"
        else:
            monkeypatch.setattr(self, "get", self.get_modern if modern else self.get_legacy)
            symbols = {
                "KVClient": self.client_modern if modern else self.client,
                "WriteMode": SimpleNamespace(NONE_L2_CACHE_EVICT=self.write_mode),
            }
            primary, old = "yr.datasystem.kv_client", "datasystem.kv_client"
        package = None
        path = ""
        for component in (primary if modern else old).split("."):
            path = f"{path}.{component}" if path else component
            current = ModuleType(path)
            monkeypatch.setitem(sys.modules, path, current)
            if package is not None:
                setattr(package, component, current)
            package = current
        assert package is not None
        vars(package).update(symbols)
        if not modern:
            monkeypatch.setitem(sys.modules, primary, None)
        monkeypatch.setitem(OmniConnectorFactory._registry, name, _blocked)

    def client(self, host, port):
        self.setups.append(((host, port), {}))
        return self

    def client_modern(self, host, port, *, req_timeout_ms=0):
        self.setups.append(((host, port), {"req_timeout_ms": req_timeout_ms}))
        return self

    def init(self):
        self.initialized += 1
        if self.fail_setup:
            raise RuntimeError("init failed")

    def setup(self, host, metadata, segment, localbuf, proto, rdma, master):
        self.setups.append((host, metadata, segment, localbuf, proto, rdma, master))
        if self.fail_setup:
            raise RuntimeError("setup failed")
        return self.setup_rc

    def put(self, key, data, pin):
        assert pin.soft_pin_action is self.pin
        self.set(key, data, self.write_mode)
        return self.put_rc

    def set(self, key, val, write_mode=None, ttl_second=0):
        assert write_mode is self.write_mode and ttl_second == 0
        self.writes.append((key, val))
        if self.block_write:
            self.entered.set()
            assert self.resume.wait(5)
        if self.fail_put:
            raise RuntimeError("set failed")
        self.data[key] = val

    def get(self, key):
        return self._read(key)

    def get_legacy(self, keys, convert_to_str, sub_timeout_ms):
        return self._read(keys, convert_to_str, sub_timeout_ms)

    def get_modern(self, keys=None, convert_to_str=False):
        assert isinstance(keys, list) and convert_to_str is False
        values = self._read(keys, convert_to_str)
        if values[0] is None:
            raise RuntimeError("code: [Key not found], msg: [Cannot get objects from worker]")
        return values

    def _read(self, *args):
        self.reads.append(args)
        if self.fail_reads:
            self.fail_reads -= 1
            raise RuntimeError("retry")
        keys = args[0]
        value = self.data.get(keys if isinstance(keys, str) else keys[0])
        if self.block_read:
            self.entered.set()
            assert self.resume.wait(5)
        return value if isinstance(keys, str) else [value]

    def close(self):
        self.closed += 1
        self.done.set()


@pytest.mark.parametrize("name,separator", [(MC, "@"), (YR, ":")])
@pytest.mark.parametrize("modern", [True, False])
def test_sdk_abis_and_native_wire(monkeypatch, name, separator, modern):
    sdk = _SDK()
    sdk.install(monkeypatch, name, modern)
    payload = {"x": torch.arange(64, dtype=torch.bfloat16)[::3], "meta": {"turn": 4, "done": True}}
    expected = OmniSerde().serialize(payload)
    monkeypatch.setattr(OmniSerde, "__init__", _blocked)
    options: dict[str, object] = {"host": "example"}
    if name == MC:
        options.update(metadata_server="meta", master="master", segment=65536, localbuf=32768, proto="tcp")
    else:
        options.update(port="32003", get_sub_timeout_ms=2300)
        if modern:
            options["request_timeout_ms"] = 350
    with _endpoint(name, **options) as endpoint:
        assert endpoint.name == name and endpoint.backend == "rust"
        if name == MC:
            assert sdk.setups == [("example", "meta", 65536, 32768, "tcp", "", "master")]
        else:
            assert sdk.initialized == 1
            assert sdk.setups == [(("example", 32003), {"req_timeout_ms": 350} if modern else {})]
        key = f"r{separator}0_1"
        assert type(endpoint)._make_key("r", "0", "1") == "r@0_1"
        assert endpoint._make_key("r", "0", "1", separator) == key
        assert endpoint.put("0", "1", "r", payload) == (True, len(expected), None)
        assert sdk.writes == [(key, expected)]
        got, size = endpoint.get(0, 1, "r")
        assert size == len(expected)
        torch.testing.assert_close(got, payload)
        if name == MC:
            assert sdk.reads == [(key,)]
        else:
            assert sdk.reads == [([key], False) if modern else ([key], False, 2300)]
        assert not endpoint.cleanup("r")
        assert endpoint.cleanup_prefix("r") == 0
        endpoint.reap_consumed()
        assert endpoint.get_wakeup_generation() is None
        assert not endpoint.wait_for_change(0, timeout=1.0)
        sdk.data[key] = memoryview(expected)
        again, n = endpoint.get_with_deadline(0, 1, "r", None, deadline=time.monotonic() + 2)
        torch.testing.assert_close(again, payload)
        assert n == size
        if name == YR and not modern:
            assert 0 < sdk.reads[-1][2] <= 2000
        stats = endpoint.health()
        assert (stats["status"], stats["host"]) == ("healthy", "example")
        assert (stats["puts"], stats["gets"], stats["bytes_transferred"]) == (1, 2, size)
        assert (stats["errors"], stats["timeouts"], stats["outstanding_reads"]) == (0, 0, 0)
        assert stats["master" if name == MC else "port"] == ("master" if name == MC else 32003)
    endpoint.close()
    assert sdk.closed == (1 if name == MC else 0)
    assert endpoint.health()["status"] == "closed"
    with pytest.raises(RuntimeError, match="closed"):
        endpoint.get(0, 1, "r")


@pytest.mark.parametrize("rc,success", [(None, True), (0, True), (True, True), (False, False), (1, False), (-5, False)])
def test_mooncake_status_codes(monkeypatch, rc, success):
    sdk = _SDK()
    sdk.install(monkeypatch, MC)
    sdk.put_rc = rc
    with _endpoint(MC) as endpoint:
        ok, size, receipt = endpoint.put("a", "b", "x", 3)
        assert ok == success and size == int(success) and receipt is None
        assert endpoint.health()["errors"] == int(not success)


@pytest.mark.parametrize("name", [MC, YR])
def test_sdk_failures_and_malformed_data(monkeypatch, name):
    sdk = _SDK()
    sdk.install(monkeypatch, name)
    sdk.fail_setup = True
    with pytest.raises(RuntimeError, match="failed"):
        _endpoint(name)
    if name == MC:
        assert sdk.closed == 1
        sdk.fail_setup = False
        sdk.setup_rc = -1
        with pytest.raises(RuntimeError, match="setup failed"):
            _endpoint(name)
        assert sdk.closed == 2

    sdk.fail_setup, sdk.setup_rc = False, 0
    with _endpoint(name) as endpoint:
        sdk.fail_put = True
        assert endpoint.put(0, 1, "r", 8) == (False, 0, None)
        sdk.fail_put = False
        sdk.data["r@0_1" if name == MC else "r:0_1"] = b"\xc1"
        with pytest.raises(PermanentTransferError, match="invalid store payload"):
            endpoint.get(0, 1, "r")
        assert len(sdk.reads) == 1
        assert endpoint.health()["errors"] == 2


@pytest.mark.parametrize(
    ("name", "bad"),
    [
        (MC, {"segment": 0}),
        (MC, {"host": ""}),
        (MC, {"localbuf": -1}),
        (YR, {"port": 65536}),
        (YR, {"port": True}),
        (YR, {"get_sub_timeout_ms": 1 << 40}),
    ],
)
def test_invalid_configuration_rejected_before_sdk_import(native, name, bad):
    for constructor in (native.NativeEndpoint, native.resolve_native_spec):
        with pytest.raises(ValueError, match="invalid store"):
            constructor(name, bad)


@pytest.mark.parametrize("name", [MC, YR])
def test_missing_sdk_fails_closed(monkeypatch, name):
    for module in ("mooncake.store", "mooncake", "yr.datasystem.kv_client", "datasystem.kv_client"):
        monkeypatch.setitem(sys.modules, module, None)
    monkeypatch.setitem(OmniConnectorFactory._registry, name, _blocked)
    with pytest.raises(ModuleNotFoundError):
        _endpoint(name)


def test_mooncake_retry_limit_and_short_deadline(monkeypatch):
    sdk = _SDK()
    sdk.install(monkeypatch, MC)
    with _endpoint(MC) as endpoint:
        sdk.fail_reads = 2
        sdk.data["known@a_b"] = b"\x08"
        assert endpoint.get("a", "b", "known") == (8, 1)
        assert sdk.reads == [("known@a_b",)] * 3
        assert endpoint.get_with_deadline("a", "b", "lost", deadline=0.0) is None
        assert len(sdk.reads) == 3
        assert endpoint.get("a", "b", "lost") is None
        assert len(sdk.reads) == 23
        assert endpoint.get_with_deadline("a", "b", "lost", deadline=time.monotonic() + 0.08) is None
        assert 23 < len(sdk.reads) <= 25
        assert endpoint.health()["timeouts"] == 3


def _wait_retired(endpoint):
    end = time.monotonic() + 2
    while endpoint.health()["outstanding_reads"]:
        assert time.monotonic() < end
        time.sleep(0.005)


@pytest.mark.parametrize("name", [MC, YR])
@pytest.mark.parametrize("action", ["timeout", "abandon", "close"])
def test_isolated_get_retains_lease_through_real_return(monkeypatch, name, action):
    sdk = _SDK()
    sdk.install(monkeypatch, name)
    sdk.block_read = True
    with _endpoint(name) as endpoint:
        key = "old@0_1" if name == MC else "old:0_1"
        sdk.data[key] = b"\x05"
        with ThreadPoolExecutor(max_workers=1) as pool:
            deadline = time.monotonic() + (0.2 if action == "timeout" else 5)
            result = pool.submit(endpoint.get_with_deadline, 0, 1, "old", deadline=deadline)
            try:
                assert sdk.entered.wait(1)
                assert endpoint.health()["outstanding_reads"] == 1
                assert endpoint.get_with_deadline(0, 1, "old", deadline=deadline) is None
                if action == "abandon":
                    endpoint.abandon_get("old")
                elif action == "close":
                    endpoint.close()
                assert result.result(timeout=1.5) is None
                assert sdk.closed == 0
                if action != "close":
                    assert endpoint.get(0, 1, "old") is None
                    assert endpoint.health()["abandoned_reads"] == 1
                    assert len(sdk.reads) == 1
                    assert endpoint.put(0, 1, "old", 42)[0]
                    assert endpoint.put(0, 1, "other", 77)[0]
                    sdk.block_read = False
                    assert endpoint.get(0, 1, "other") == (77, 1)
                else:
                    assert not endpoint.health()["drained"]
                    assert not endpoint.drain(timeout=0.01)
            finally:
                sdk.resume.set()
        if action == "close":
            assert endpoint.drain(timeout=2) and endpoint.health()["drained"]
            if name == MC:
                assert sdk.done.wait(2) and sdk.closed == 1
        else:
            _wait_retired(endpoint)
            sdk.block_read = False
            assert endpoint.get(0, 1, "old") == (42, 1)
            assert endpoint.health()["gets"] == 2


def test_concurrent_close_does_not_retire_sdk_during_write(monkeypatch):
    sdk = _SDK()
    sdk.install(monkeypatch, MC)
    sdk.block_write = True
    with _endpoint(MC) as endpoint, ThreadPoolExecutor(max_workers=1) as pool:
        sent = pool.submit(endpoint.put, 0, 1, "key", 1)
        try:
            assert sdk.entered.wait(2)
            assert endpoint.health()["outstanding_writes"] == 1
            assert not endpoint.put(0, 1, "key", 2)[0]
            endpoint.close()
            assert sdk.closed == 0
        finally:
            sdk.resume.set()
        assert sent.result(timeout=2) == (True, 1, None)
        assert sdk.done.wait(2) and sdk.closed == 1


@pytest.mark.parametrize("name", [MC, YR])
def test_reference_and_rust_share_the_same_keys_and_frames(monkeypatch, name):
    from vllm_omni.distributed.omni_connectors.connectors import mooncake_store_connector, yuanrong_connector

    python, rust = _SDK(), _SDK()
    rust.data = python.data
    if name == MC:
        module = mooncake_store_connector
        monkeypatch.setattr(module, "MooncakeDistributedStore", lambda: python)
        monkeypatch.setattr(module, "ReplicateConfig", SimpleNamespace)
        monkeypatch.setattr(module, "SoftPinAction", SimpleNamespace(ENABLE=python.pin))
        reference = module.MooncakeStoreConnector({})
    else:
        monkeypatch.setattr(python, "get", python.get_legacy)
        monkeypatch.setattr(yuanrong_connector, "KVClient", python.client)
        monkeypatch.setattr(yuanrong_connector, "SetParam", SimpleNamespace)
        monkeypatch.setattr(yuanrong_connector, "WriteMode", SimpleNamespace(NONE_L2_CACHE_EVICT=python.write_mode))
        reference = yuanrong_connector.YuanrongConnector({})
    rust.install(monkeypatch, name)
    payload = {"x": torch.arange(9, dtype=torch.bfloat16)[::2], "meta": {"end": True}}
    try:
        with _endpoint(name) as endpoint:
            for tx, rx in ((reference, endpoint), (endpoint, reference)):
                ok, size, metadata = tx.put("0", "1", "route", payload)
                assert ok and metadata is None
                got, n = rx.get("0", "1", "route")
                assert size == n
                torch.testing.assert_close(got, payload)
            assert python.writes == rust.writes
    finally:
        reference.close()


@pytest.mark.parametrize("name", [MC, YR])
def test_store_typed_view_reports_frame_bytes(monkeypatch, name):
    sdk = _SDK()
    sdk.install(monkeypatch, name)
    with _endpoint(name) as endpoint:
        key = "r@0_1" if name == MC else "r:0_1"
        sdk.data[key] = memoryview(b"\x93\x01\x02\x03").cast("H", (2, 1))
        assert endpoint.get(0, 1, "r") == ([1, 2, 3], 4)


@pytest.mark.parametrize("name", [MC, YR])
def test_bad_client_abi_is_not_a_miss(monkeypatch, name):
    sdk = _SDK()
    sdk.install(monkeypatch, name)
    monkeypatch.setattr(sdk, "get", None)
    with pytest.raises(RuntimeError, match="requires callable get"):
        _endpoint(name)
    monkeypatch.setattr(sdk, "get", lambda: None)
    with _endpoint(name) as endpoint:
        with pytest.raises(PermanentTransferError):
            endpoint.get("0", "1", "bad")
        assert endpoint.health()["errors"] == 1


def test_isolated_get_capacity_no_overflow_or_queue(monkeypatch):
    sdk = _SDK()
    sdk.install(monkeypatch, YR)
    sdk.block_read = True
    with _endpoint(YR, get_sub_timeout_ms=0) as endpoint, ThreadPoolExecutor(max_workers=32) as pool:
        end = time.monotonic() + 4
        calls = [pool.submit(endpoint.get_with_deadline, 0, 1, str(i), deadline=end) for i in range(32)]
        try:
            while len(sdk.reads) < 32:
                assert time.monotonic() < end - 1
                time.sleep(0.005)
            assert endpoint.get_with_deadline(0, 1, "overflow", deadline=time.monotonic() + 0.2) is None
            assert endpoint.health()["outstanding_reads"] == len(sdk.reads) == 32
        finally:
            sdk.resume.set()
        assert all(call.result(timeout=2) is None for call in calls)
        assert len(sdk.reads) == 32
        assert endpoint.health()["outstanding_reads"] == 0


@pytest.mark.parametrize("name", [MC, YR])
@pytest.mark.parametrize("deadline", [False, True])
def test_same_key_writer_satisfies_waiter(monkeypatch, name, deadline):
    sdk = _SDK()
    sdk.install(monkeypatch, name)
    with _endpoint(name, get_sub_timeout_ms=800) as endpoint, ThreadPoolExecutor(max_workers=1) as pool:
        if deadline:
            result = pool.submit(endpoint.get_with_deadline, 0, 1, "wait", deadline=time.monotonic() + 2)
        else:
            result = pool.submit(endpoint.get, 0, 1, "wait")
        cutoff = time.monotonic() + 1
        while not sdk.reads:
            assert time.monotonic() < cutoff
            time.sleep(0.002)
        assert endpoint.put(0, 1, "wait", 12)[0]
        assert result.result(timeout=2) == (12, 1)
        assert len(sdk.reads) >= 2
        assert endpoint.health()["sdk_errors"] == 0
    assert endpoint.drain(timeout=2)


@pytest.mark.parametrize("request_ms", [None, 0, 350])
def test_yuanrong_zero_wait_is_one_probe_with_independent_rpc_timeout(monkeypatch, request_ms):
    sdk = _SDK()
    sdk.install(monkeypatch, YR)
    opts = {} if request_ms is None else {"request_timeout_ms": request_ms}
    with _endpoint(YR, get_sub_timeout_ms=0, **opts) as endpoint:
        assert endpoint.get(0, 1, "missing") is None
        assert len(sdk.reads) == 1
        assert sdk.setups == [(("127.0.0.1", 35001), {"req_timeout_ms": request_ms or 0})]
        assert endpoint.health()["sdk_errors"] == 0
        sdk.fail_reads = 1
        with pytest.raises(RuntimeError, match="retry"):
            endpoint.get(0, 1, "down")
        stats = endpoint.health()
        assert stats["errors"] == stats["sdk_errors"] == stats["timeouts"] == 1
        assert "retry" in stats["last_sdk_error"]


def test_yuanrong_key_wait_and_response_cardinality(monkeypatch):
    sdk = _SDK()
    sdk.install(monkeypatch, YR)
    with _endpoint(YR, get_sub_timeout_ms=80) as endpoint:
        assert endpoint.get(0, 1, "missing") is None
        assert 1 < len(sdk.reads) <= 8
        monkeypatch.setattr(sdk, "get", lambda keys, raw: [b"\x01", b"\x02"])
        with pytest.raises(PermanentTransferError, match="one Yuanrong frame"):
            endpoint.get(0, 1, "bad")
    sdk.install(monkeypatch, YR, modern=False)
    with pytest.raises(ValueError, match="request_timeout_ms"):
        _endpoint(YR, request_timeout_ms=42)


def test_thread_start_failure_releases_key_and_permit(monkeypatch):
    sdk = _SDK()
    sdk.install(monkeypatch, MC)
    retained = []

    def fail_start(thread):
        retained.append(thread)
        raise RuntimeError("cannot start test thread")

    with _endpoint(MC) as endpoint:
        with monkeypatch.context() as mp:
            mp.setattr(threading.Thread, "start", fail_start)
            for _ in range(35):
                with pytest.raises(RuntimeError, match="cannot start test thread"):
                    endpoint.get_with_deadline(0, 1, "retained", deadline=time.monotonic() + 1)
                assert not endpoint.health()["outstanding_reads"]
        assert endpoint.put(0, 1, "retained", 2)[0]
        assert endpoint.get_with_deadline(0, 1, "retained", deadline=time.monotonic() + 1) == (2, 1)
    assert len(retained) == 35 and endpoint.drain(timeout=1)
    assert sdk.closed == 1


def test_idle_sdk_close_has_a_bounded_caller_and_joinable_retirement(monkeypatch):
    sdk = _SDK()
    sdk.install(monkeypatch, MC)
    callers = []

    def close():
        callers.append(threading.current_thread())
        sdk.entered.set()
        assert sdk.resume.wait(5)
        sdk.done.set()

    monkeypatch.setattr(sdk, "close", close)
    endpoint = _endpoint(MC)
    with ThreadPoolExecutor(max_workers=1) as pool:
        result = pool.submit(endpoint.close)
        try:
            assert sdk.entered.wait(2)
            result.result(timeout=0.6)
            assert len(callers) == 1 and not callers[0].daemon and callers[0].name == "omni-store-close"
            assert not endpoint.health()["drained"] and not endpoint.drain(timeout=0.01)
            assert not sdk.done.is_set()
        finally:
            sdk.resume.set()
    assert endpoint.drain(timeout=2) and sdk.done.is_set()
    assert not callers[0].is_alive()
    endpoint.close()
    assert len(callers) == 1


def test_retirement_start_failure_fences_client_and_allows_drain_retry(monkeypatch):
    sdk = _SDK()
    sdk.install(monkeypatch, MC)
    endpoint = _endpoint(MC)
    retained = []

    def fail(thread):
        retained.append(thread)
        raise RuntimeError("failed retirement start")

    with monkeypatch.context() as mp:
        mp.setattr(threading.Thread, "start", fail)
        with pytest.raises(RuntimeError, match="failed retirement start"):
            endpoint.close()
        assert not endpoint.health()["drained"] and sdk.closed == 0
        with pytest.raises(RuntimeError, match="closed"):
            endpoint.put(0, 1, "no-reuse", 4)
    assert endpoint.drain(timeout=2)
    assert sdk.closed == 1 and len(retained) == 1
    endpoint.close()
    assert sdk.closed == 1


def test_retirement_start_failure_without_retry_releases_client(monkeypatch):
    sdk = _SDK()
    sdk.install(monkeypatch, MC)

    def fail(thread):
        raise RuntimeError("cannot start retirement")

    monkeypatch.setattr(threading.Thread, "start", fail)
    with pytest.raises(RuntimeError, match="cannot start retirement"), _endpoint(MC):
        pass
    gc.collect()
    assert sdk.closed == 1


def test_close_racing_final_write_does_not_block_the_writer_on_sdk_teardown(monkeypatch):
    sdk = _SDK()
    sdk.install(monkeypatch, MC)
    sdk.block_write = True
    closing, release = threading.Event(), threading.Event()

    def close():
        closing.set()
        assert release.wait(5)
        sdk.done.set()

    monkeypatch.setattr(sdk, "close", close)
    endpoint = _endpoint(MC)
    with ThreadPoolExecutor(max_workers=1) as pool:
        sent = pool.submit(endpoint.put, 0, 1, "key", 1)
        try:
            assert sdk.entered.wait(2)
            endpoint.close()
            sdk.resume.set()
            assert closing.wait(2)
            assert sent.result(timeout=0.6) == (True, 1, None)
            assert not endpoint.drain()
        finally:
            release.set()
            sdk.resume.set()
    assert endpoint.drain(timeout=2) and sdk.done.is_set()


def test_atexit_closes_idle_store_without_starting_a_new_thread():
    program = """
import atexit, sys, threading
from types import ModuleType, SimpleNamespace
import _omni_shm

class Store:
    def setup(self, *args): return 0
    def put(self, key, payload, pin): return 0
    def get(self, key): return None
    def close(self):
        assert threading.current_thread() is threading.main_thread()
        print("sdk-closed", flush=True)

sys.modules["mooncake"] = package = ModuleType("mooncake")
sys.modules["mooncake.store"] = sdk = package.store = ModuleType("mooncake.store")
sdk.MooncakeDistributedStore = Store
sdk.SoftPinAction = SimpleNamespace(ENABLE=1)
sdk.ReplicateConfig = SimpleNamespace
endpoint = _omni_shm.NativeEndpoint("MooncakeStoreConnector", {})
def deny_start(self):
    raise RuntimeError("new threads are disabled during shutdown")
threading.Thread.start = deny_start
atexit.register(endpoint.close)
"""
    proc = subprocess.run([sys.executable, "-c", program], capture_output=True, timeout=12, text=True)
    assert proc.returncode == 0, proc.stderr[-600:]
    assert proc.stdout.splitlines() == ["sdk-closed"] and "Exception ignored" not in proc.stderr


def test_late_sdk_failure_is_counted_after_waiter_expiry(monkeypatch):
    sdk = _SDK()
    sdk.install(monkeypatch, MC)

    def delayed_error(key):
        sdk.entered.set()
        assert sdk.resume.wait(5)
        raise RuntimeError("late RPC error")

    monkeypatch.setattr(sdk, "get", delayed_error)
    with _endpoint(MC) as endpoint:
        try:
            assert endpoint.get_with_deadline(0, 1, "delayed", deadline=time.monotonic() + 0.15) is None
            assert sdk.entered.is_set()
        finally:
            sdk.resume.set()
        _wait_retired(endpoint)
        stats = endpoint.health()
        assert stats["timeouts"] == stats["sdk_errors"] == 1
        assert "late RPC error" in stats["last_sdk_error"]


@pytest.mark.parametrize("explicit_close", [True, False])
def test_interpreter_exit_waits_for_registered_call(explicit_close):
    # This subprocess deliberately exits without a drain. A detached Rust
    # worker could be inside a Python SDK call at finalization.
    program = """
import sys, threading, time
from types import ModuleType, SimpleNamespace
import _omni_shm

class API:
    def __init__(self, host, port): pass
    def init(self): pass
    def set(self, key, val, write_mode): pass
    def get(self, keys, convert_to_str=False):
        assert not threading.current_thread().daemon
        print('in-sdk', flush=True)
        time.sleep(0.65)
        print('sdk-returned', flush=True)
        return [b'x']

sys.modules['yr'] = yr = ModuleType('yr')
sys.modules['yr.datasystem'] = yr.datasystem = ModuleType('yr.datasystem')
sys.modules['yr.datasystem.kv_client'] = kv = yr.datasystem.kv_client = ModuleType('yr.datasystem.kv_client')
kv.KVClient = API
kv.WriteMode = SimpleNamespace(NONE_L2_CACHE_EVICT=1)
e = _omni_shm.NativeEndpoint('YuanrongConnector', {})
assert e.get_with_deadline('0', '1', 'late', deadline=time.monotonic() + 0.15) is None
if int(sys.argv[1]):
    e.close()
    assert not e.drain()
print('caller-exit', flush=True)
"""
    proc = subprocess.run(
        [sys.executable, "-c", program, str(int(explicit_close))], capture_output=True, timeout=12, text=True
    )
    assert proc.returncode == 0, proc.stderr[-600:]
    assert proc.stdout.splitlines() == ["in-sdk", "caller-exit", "sdk-returned"]
    assert "Fatal Python error" not in proc.stderr and "Exception in thread" not in proc.stderr

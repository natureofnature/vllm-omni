# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""CPU doubles under the real Linux launch group. No imported address is dereferenced."""

from __future__ import annotations

import ctypes
import mmap
import os
import socket
import sys
import threading
import time
import traceback
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tests.distributed.omni_connectors import _read_double as hw
from tests.distributed.omni_connectors import test_ordered_mooncake as paired
from tests.distributed.omni_connectors import test_ordered_stores as stores

SIZE = 12 << 20
HIP = "4" * 64


class _Registration(hw._Descriptor):
    @property
    def ipc_handle(self):
        return bytes([self.handle]) * 64


def _sdk(patch, env, stage, fault, native):
    class Engine(hw._Mori):
        def __init__(self, key, config):
            if fault == "second" and self.env.engines:
                raise RuntimeError("second engine refused")
            super().__init__(key, config)
            self._engine = self
            self.port = {"port": 17, "sentinel": 65535}.get(fault, 0)
            self.incarnation = os.getpid() * 10 + len(env.engines)
            self.detached = False

        def CreateBackend(self, kind, settings):
            assert kind == "xgmi" and settings == (64, 64)

        def create_backend(self, *args):
            raise AssertionError("implicit backend selection")

        def get_engine_desc(self):
            return hw._Descriptor(
                key=self.key,
                host=hw.HOST,
                port=self.port,
                pid=os.getpid() + (1 if fault == "pid" else 0),
                incarnation=self.incarnation,
                hostname=socket.gethostname(),
                node_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
            )

        def register_torch_tensor(self, tensor):
            assert tensor.nbytes == SIZE and not tensor.cpu().any()
            desc = super().register_torch_tensor(tensor)
            self.local = _Registration(
                **vars(desc),
                device_bus_id="" if fault == "bus" else f"gpu-{stage}",
                handle=0 if fault == "empty" else stage + 1,
            )
            return self.local

        def register_remote_engine(self, remote):
            super().register_remote_engine(remote)
            # The other address space is represented by this known wire fixture.
            data = paired._feature(native) if stage == 1 else paired._audio(native)
            self.env.engines.append(SimpleNamespace(key=remote.key, data=data))

        def deregister_remote_engine(self, remote):
            super().deregister_remote_engine(remote)
            # The vendor only logs IPC close failures. No proof of unmapping.
            self.detached = True

        def remove_backend(self, kind):
            assert kind == "xgmi" and self.registered is None
            self.finalized = True

    def wait_for(self, millis):
        assert 0 <= millis <= 5
        if fault in ("near", "late"):
            # The test transfer has a 1400ms deadline. Model success on
            # both sides of that boundary, including a delayed SDK return.
            time.sleep(1.05 if fault == "near" else 1.6)
        if fault != "timeout":
            hw._Status.Wait(self)

    patch.setattr(hw._Status, "WaitFor", wait_for, raising=False)
    library = sys.modules["libmori_pybinds"]
    patch.setattr(library, "IOEngine", Engine, raising=False)
    patch.setattr(env.sdk, "IOEngine", Engine)
    patch.setattr(env.sdk, "XgmiBackendConfig", lambda *args: args, raising=False)
    patch.setattr(env.sdk.BackendType, "XGMI", "xgmi", raising=False)
    if fault == "error":
        env.fault = "error"
    if fault in ("collision", "same_device"):
        original_unpack = hw._Descriptor.unpack

        def unpack(cls, value):
            data = original_unpack(value)
            if hasattr(data, "handle"):
                data = cls(**vars(data))
                if fault == "same_device":
                    data.device_bus_id = f"gpu-{stage}"
            elif fault == "collision":
                data.key = env.engines[0].key
            return data

        patch.setattr(hw._Descriptor, "unpack", classmethod(unpack))
    patch.setattr(library, "MemoryDesc", _Registration)
    patch.setattr(env.sdk, "MemoryDesc", _Registration)
    return Engine


def _arena(patch, fault, path):
    versions = {
        "different_minor": "7.20.1",
        "old": "7.1.x",
        "no_hip": None,
        "no_hash": "7.2.26015-",
        "bad_build": "7.2.x",
    }
    patch.setattr(torch.version, "hip", versions.get(fault, "7.2.26015-abc"))
    if fault == "override":
        patch.setenv("MORI_DISABLE_AUTO_XGMI", "1")
    patch.setattr(torch.cuda.memory, "get_allocator_backend", lambda: "native")
    empty = torch.empty
    tensor_type = type(empty(1, device="cuda:0"))
    segments = []

    def allocate(*args, **kwargs):
        if kwargs.get("device") != "cuda:0":
            return empty(*args, **kwargs)
        assert args == (SIZE,)
        data = torch.frombuffer(mmap.mmap(-1, SIZE), dtype=torch.uint8).as_subclass(tensor_type)
        base = data.data_ptr()
        block = dict(address=base, requested_size=SIZE, size=SIZE, state="active_allocated")
        segments.append(
            dict(
                device=0,
                address=base,
                total_size=SIZE,
                allocated_size=SIZE,
                active_size=SIZE,
                is_expandable=False,
                blocks=[block, block] if fault == "subblock" else [block],
            )
        )
        return data

    def query(base, length, address):
        assert vars(query)["restype"] is ctypes.c_int
        assert vars(query)["argtypes"] == [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.c_void_p,
        ]
        base._obj.value = address.value
        length._obj.value = SIZE + (4096 if fault == "extent" else 0)
        return int(fault == "range_error")

    original = ctypes.CDLL

    def load(name, flags, *args, **kwargs):
        if Path(name) == path / "mori/libamdhip64.so":
            assert flags == os.RTLD_NOLOAD | os.RTLD_NOW
            return SimpleNamespace(hipMemGetAddressRange=query)
        return original(name, flags, *args, **kwargs)

    patch.setattr(torch.cuda, "memory_snapshot", lambda: segments)
    patch.setattr(torch, "empty", allocate)
    patch.setattr(ctypes, "CDLL", load)


def _actor(native, stage, extra, conn, fault, env, sdk):
    def create():
        return native.Endpoint(stage, "generation" if stage == 2 else "ar", True, extra, 4)

    def handles():
        return [
            (e.registered is not None, e.closed, e.finalized, e.detached) for e in env.engines if isinstance(e, sdk)
        ]

    try:
        endpoint = create()
    except (ValueError, RuntimeError) as error:
        conn.send({"refused": str(error), "handles": handles()})
        return
    errors = []

    def pump():
        try:
            endpoint.run()
        except RuntimeError as error:
            errors.append(str(error))

    worker = threading.Thread(target=pump)
    worker.start()
    conn.send({"start": endpoint.providers(), "handles": handles(), "pid": os.getpid()})

    def finish():
        status = endpoint.close(4)
        worker.join(2)
        assert not worker.is_alive()
        return dict(status=status, errors=errors, providers=endpoint.providers(), handles=handles())

    while True:
        command, value = conn.recv()
        if command == "authorize":
            endpoint.authorize_peer(value)
            conn.send(True)
        elif command == "publish":
            data = paired._feature(native) if stage == 0 else paired._audio(native)
            conn.send(stores._send(endpoint, "sample", data, stage))
        elif command == "consume":
            endpoint.register("sample", "sample")
            if fault and fault != "near":
                stores._eventually(lambda: endpoint.providers()["inbound"]["stopped"] == 1)
            else:
                stores._eventually(lambda: endpoint.peek("sample") is not None)
                entry = endpoint.pop("sample")
                if stage == 1:
                    assert torch.equal(entry["feature"], torch.arange(6, dtype=torch.bfloat16))
                else:
                    assert entry["codes"]["audio"] == [0, 17]
            conn.send(endpoint.providers())
        elif command == "inspect":
            conn.send(endpoint.providers())
        elif command == "park":
            conn.send(True)
            return
        elif command == "finish":
            conn.send(finish())
        elif command == "another":
            with pytest.raises(RuntimeError, match="supervision"):
                create()
            conn.send(True)
        else:
            assert command == "quit"
            return


def run(stage, extra, conn, directory, fault, _xgmi_guard):
    try:
        import _omni_shm as native

        assert _xgmi_guard.active(stage, extra["wakeup_scope"])
        torch.set_num_threads(1)
        with pytest.MonkeyPatch.context() as patch:
            patch.setitem(hw.PINS, "mori/libamdhip64.so", HIP if fault != "hip_pin" else "0" * 64)
            if fault == "source_pin":
                patch.setitem(hw.PINS, "mori/io/engine.py", "0" * 64)
            with contextmanager(hw._device)(hw.MORI, patch, directory) as env:
                sdk = _sdk(patch, env, stage, fault, native)
                _arena(patch, fault, directory)
                _actor(native, stage, extra, conn, fault, env, sdk)
        _xgmi_guard.wait_for_drain()
    except BaseException:
        conn.send({"failure": traceback.format_exc()[-2200:]})
        raise

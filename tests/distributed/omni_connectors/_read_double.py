# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU-only device and SDK doubles for native one-way READ contracts."""

import ctypes
import hashlib
import importlib.metadata
import json
import mmap
import socket
import sys
import threading
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

from vllm_omni.distributed.omni_connectors import ConnectorSpec, OmniConnectorFactory

YR = "YuanrongTransferEngineConnector"
MORI = "MoriTransferEngineConnector"
HOST = "127.0.0.1"
VARIABLE = "VLLM_OMNI_READ_KEY_EDGE"
BINARY = "408357101bc4ec818e2e8497f178cdd1d04fc553309bc5328bda9e43d245f6f2"
PINS = {
    "yr/datasystem/__init__.py": "b7d018ce5fbe2c2604b1c1cbe97540edca4852b52b996b7d383d17a9b5caabb4",
    "yr/datasystem/_transfer_engine.cpython-312-x86_64-linux-gnu.so": BINARY,
    "mori/__init__.py": "13d88d61136cc2630dd42825c8e6368626cd21232b2e6d3e8b3f28fbec595440",
    "mori/io/__init__.py": "1ee2300023d36c9ae3a2b52c93b8eb7bef0cec16efd75b3cb91d55756cec1803",
    "mori/io/engine.py": "240216907120258d57107fa1151499cbc4934d8f4e33f19acd89bf8036ffde80",
    "mori/cpp/__init__.py": "646a00bf18b6211facda0c2ee20e1fc7c7b14f94027d7dcaab70bf5cddc5e2f0",
    "mori/libmori_pybinds.so": "1" * 64,
    "mori/libmori_io.so": "2" * 64,
    "mori/libmori_application.so": "3" * 64,
}


def _pins(directory, monkeypatch):
    paths = {directory / name: digest for name, digest in PINS.items()}
    original = Path.read_bytes
    digest = vars(hashlib).get("file_digest")
    if digest is None:
        pytest.skip("requires Python 3.11 or newer")
    maps = []
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(bytes(mmap.PAGESIZE))
        if path.suffix == ".so":
            with path.open("rb") as source, mmap.mmap(source.fileno(), 0, mmap.MAP_PRIVATE, mmap.PROT_READ):
                row = next(
                    line for line in original(Path("/proc/self/maps")).splitlines() if line.endswith(bytes(path))
                )
                device, inode = row.split()[3:5]
                maps.append(b"1-2 r-xp 0 " + device + b" " + inode + b" " + bytes(path))

    def read(path):
        if str(path) == "/proc/self/maps":
            visible = [line for line in original(path).splitlines() if bytes(directory) in line]
            return b"\n".join([*maps, *visible])
        return original(path)

    def file_digest(file, algorithm, **kw):
        key = Path(file.name)
        if key in paths:
            return SimpleNamespace(hexdigest=lambda: paths[key])
        assert digest is not None
        return digest(file, algorithm, **kw)

    monkeypatch.setattr(Path, "read_bytes", read)
    monkeypatch.setattr(hashlib, "file_digest", file_digest)
    return paths


class _Result:
    def __init__(self, error=False):
        self.error = error

    def is_error(self):
        return self.error


class _Descriptor(SimpleNamespace):
    def pack(self):
        return json.dumps(vars(self)).encode()

    @classmethod
    def unpack(cls, value):
        return cls(**json.loads(value))


class _Status:
    def __init__(self, copy, failed):
        self.copy = copy
        self.failed = failed
        self.done = False

    def Wait(self):
        self.copy()
        self.done = True

    def InProgress(self):
        return not self.done

    def Failed(self):
        return self.failed

    def Succeeded(self):
        return self.done and not self.failed


class _Engine:
    env: "_Fixture"

    def __init__(self, key=None, config=None):
        if config is not None:
            assert config.host == HOST and config.port == 0
        self.key = key
        self.owner = threading.get_ident()
        self.port = 17001 + len(self.env.engines)
        self.env.engines.append(self)
        self.registered = None
        self.closed = 0
        self.finalized = False

    def _register(self, base, size):
        assert base % 4096 == 0 and size % 4096 == 0
        self.registered = base, size

    def _retire(self, base):
        assert threading.get_ident() == self.owner
        assert self.registered is not None and self.registered[0] == base
        self.closed += 1
        if self.env.fault == "unregister":
            raise RuntimeError("unknown unregister outcome")
        self.registered = None

    def _bounds(self, address, length):
        assert self.registered
        base, size = self.registered
        assert length > 0 and address % 4096 == 0
        assert base + 4096 <= address < address + length + 32 <= base + size

    def _copy(self, remote, dest, source, length):
        assert threading.get_ident() == self.owner
        self._bounds(dest, length)
        if isinstance(remote, _Engine):
            remote._bounds(source, length)
        config = self.env
        config.reads += 1
        config.started.set()
        assert config.resume.wait(10)
        if isinstance(remote, _Engine):
            remote._bounds(source, length)
        else:
            # In the subprocess fixture the descriptor belongs to the
            # peer. Never dereference an address from a different process.
            assert source > 0 and source % 4096 == 0 and len(remote.data) == length
            source = remote.data
        if config.fault == "throw":
            raise RuntimeError("SDK exception")
        if config.fault == "hold_gil":
            # PyDLL deliberately keeps the GIL for this bounded call.
            assert ctypes.PyDLL(None).usleep(500_000) == 0
        ctypes.memmove(dest, source, length)
        if config.fault == "digest":
            ctypes.memset(dest, 0x2A, 1)
        if config.fault == "guard":
            ctypes.memset(dest + length, 1, 1)


class _Yr(_Engine):
    def initialize(self, contact, protocol, device):
        assert (contact, protocol, device) == (HOST + ":0", "ascend", "npu:0")
        return _Result()

    def register_memory(self, base, size):
        self._register(base, size)
        return _Result()

    def get_rpc_port(self):
        return self.port

    def batch_transfer_sync_read(self, target, addresses, peers, sizes):
        assert len(addresses) == len(peers) == len(sizes) == 1
        remote = next(t for t in self.env.engines if target == f"{HOST}:{t.port}")
        self._copy(remote, addresses[0], peers[0], sizes[0])
        return _Result(self.env.fault == "error")

    def unregister_memory(self, base):
        self._retire(base)
        return _Result()

    def finalize(self):
        assert not self.registered
        self.finalized = True
        return _Result()


class _Mori(_Engine):
    def create_backend(self, kind, options):
        assert kind == "rdma" and options == (1, -1, 1, "polling", False)

    def get_engine_desc(self):
        return _Descriptor(key=self.key, host=HOST, port=self.port)

    def register_torch_tensor(self, tensor):
        self._register(tensor.data_ptr(), tensor.nbytes)
        self.local = _Descriptor(
            data=tensor.data_ptr(), size=tensor.nbytes, device_id=0, loc="gpu", engine_key=self.key
        )
        return self.local

    def register_remote_engine(self, remote):
        self.remote = remote
        self.env.prepared.set()
        assert self.env.submit.wait(10)

    def allocate_transfer_uid(self):
        return self.env.reads + 1

    def batch_read(self, mem, lo, peer, ro, lengths, uids):
        assert all(len(a) == 1 for a in (mem, lo, peer, ro, lengths, uids))
        assert mem[0] is self.local and peer[0].engine_key == self.remote.key
        ((n,),) = lengths
        ((dest,),), ((source,),) = lo, ro
        remote = next(t for t in self.env.engines if t.key == self.remote.key)
        task = _Status(
            lambda: self._copy(remote, self.local.data + dest, peer[0].data + source, n), self.env.fault == "error"
        )
        return [task, task] if self.env.fault == "count" else [task]

    def deregister_remote_engine(self, remote):
        assert self.remote is remote

    def deregister_memory(self, desc):
        assert desc is self.local
        self._retire(desc.data)

    def remove_backend(self, kind):
        assert kind == "rdma" and not self.registered
        self.finalized = True


def _devices(monkeypatch, kind):
    class DeviceTensor(torch.Tensor):
        @property
        def device(self):
            return SimpleNamespace(type=kind, index=0)

        def cpu(self):
            return self.as_subclass(torch.Tensor)

        def to(self, *args, **kwargs):
            target = args[0] if args else kwargs.get("device")
            if str(target) == "cpu":
                return self.cpu().to(*args, **kwargs)
            return super().to(*args, **kwargs)

    stream = SimpleNamespace(synchronize=lambda: None)
    monkeypatch.setattr(torch.accelerator, "current_stream", lambda device: stream)
    backend = SimpleNamespace(
        current_stream=lambda index: stream,
        is_available=lambda: True,
        set_device=lambda index: None,
        current_device=lambda: 0,
        device_count=lambda: 1,
    )
    if kind == "cuda":
        monkeypatch.setattr(torch.version, "hip", "6.4", raising=False)
        for name, value in vars(backend).items():
            monkeypatch.setattr(torch.cuda, name, value)
    else:
        monkeypatch.setattr(torch, "npu", backend, raising=False)
        monkeypatch.setitem(sys.modules, "torch_npu", ModuleType("torch_npu"))
    original = torch.empty

    def empty(*args, **kwargs):
        if kwargs.get("device") in (kind + ":0", SimpleNamespace(type=kind, index=0)):
            kwargs["device"] = "cpu"
            return original(*args, **kwargs).as_subclass(DeviceTensor)
        return original(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", empty)


class _Fixture:
    paths: dict[Path, str]
    sdk: ModuleType

    def __init__(self, name, port):
        self.name, self.port = name, port
        self.engines = []
        self.endpoints = []
        self.started, self.resume = threading.Event(), threading.Event()
        self.prepared, self.submit = threading.Event(), threading.Event()
        self.resume.set()
        self.submit.set()
        self.reads = 0
        self.fault = ""

    def options(self, source, **overrides):
        options = dict(
            role="sender" if source else "receiver",
            from_stage=0,
            to_stage=1,
            implementation="rust",
            experimental_read=True,
            wakeup_scope="pair",
            control_key_env=VARIABLE,
            host=HOST,
            memory_pool_size=16384,
            max_pending_transfers=2,
            transfer_timeout_ms=2000,
            control_timeout_ms=150,
        )
        if self.name == YR:
            options.update(protocol="ascend", memory_pool_device="npu:0")
        else:
            options.update(
                protocol="rdma",
                memory_pool_device="cuda:0",
                sdk_version="0.0.1",
                sdk_sha256="1" * 64,
                sdk_io_sha256="2" * 64,
                sdk_application_sha256="3" * 64,
            )
        if source:
            options.update(zmq_port=self.port)
        else:
            options.update(sender_host=HOST, sender_zmq_port=self.port)
        options.update(overrides)
        return options

    def open(self, source, **overrides):
        options = self.options(source, **overrides)
        endpoint = OmniConnectorFactory.create_connector(ConnectorSpec(self.name, options))
        self.endpoints.append(endpoint)
        return endpoint


@pytest.fixture(params=[YR, MORI])
def devices(request, monkeypatch, tmp_path):
    yield from _device(request.param, monkeypatch, tmp_path)


@pytest.fixture
def mori_device(monkeypatch, tmp_path):
    yield from _device(MORI, monkeypatch, tmp_path)


def _device(name, monkeypatch, tmp_path):
    native = pytest.importorskip("_omni_shm")
    if getattr(native, "NATIVE_DEVICE_READ_API_VERSION", None) != 1:
        pytest.skip("requires native control-zmq READ support")
    with socket.socket() as probe:
        probe.bind((HOST, 0))
        env = _Fixture(name, probe.getsockname()[1])
    monkeypatch.setenv(VARIABLE, bytes(range(32)).hex())
    monkeypatch.delenv("MORI_DISABLE_AUTO_XGMI", raising=False)
    monkeypatch.setattr(_Engine, "env", env, raising=False)
    env.paths = _pins(tmp_path, monkeypatch)
    _devices(monkeypatch, "npu" if env.name == YR else "cuda")

    def install(module, path, **kwargs):
        obj = ModuleType(module)
        obj.__file__ = str(tmp_path / path)
        vars(obj).update(kwargs)
        monkeypatch.setitem(sys.modules, module, obj)
        return obj

    versions = {"amd_mori": "0.0.1", "openyuanrong-datasystem": "0.10.1"}
    version = importlib.metadata.version
    monkeypatch.setattr(
        importlib.metadata, "version", lambda name: versions[name] if name in versions else version(name)
    )
    if env.name == YR:
        install("yr", "yr/__init__.py")
        install("yr.datasystem", "yr/datasystem/__init__.py")
        env.sdk = install(
            "yr.datasystem._transfer_engine",
            "yr/datasystem/_transfer_engine.cpython-312-x86_64-linux-gnu.so",
            Result=_Result,
            TransferEngine=_Yr,
        )
    else:
        install("mori", "mori/__init__.py", __version__="0.0.1")
        install("mori.cpp", "mori/cpp/__init__.py", io_sim_enabled=lambda: False)
        install("mori.io.engine", "mori/io/engine.py")
        common = {"EngineDesc": _Descriptor, "MemoryDesc": _Descriptor}
        install("libmori_pybinds", "mori/libmori_pybinds.so", TransferStatus=_Status, **common)
        env.sdk = install(
            "mori.io",
            "mori/io/__init__.py",
            IOEngine=_Mori,
            IOEngineConfig=SimpleNamespace,
            RdmaBackendConfig=lambda *args: args,
            BackendType=SimpleNamespace(RDMA="rdma"),
            PollCqMode=SimpleNamespace(POLLING="polling"),
            MemoryLocationType=SimpleNamespace(GPU="gpu"),
            **common,
        )
    yield env
    env.resume.set()
    env.submit.set()
    for ep in reversed(env.endpoints):
        ep.close()
        ep.drain(timeout=2)

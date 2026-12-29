# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPython exit probes. Also runnable without torch/pytest on each supported Python."""

import multiprocessing
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace


def _serve(scenario):
    import _omni_shm as native

    # No model execution or decoding here. Supply the model ABI type names
    # only, so this process can run with python -S and just the extension.
    sys.modules["torch"] = torch = ModuleType("torch")
    vars(torch).update(Tensor=type("Tensor", (), {}), cat=tuple)
    sys.modules["vllm_omni"] = ModuleType("vllm_omni")
    sys.modules["vllm_omni.outputs"] = outputs = ModuleType("vllm_omni.outputs")
    vars(outputs).update(SchedulingMetadataUpdate=SimpleNamespace)
    called = threading.Event()
    release = threading.Event()
    closed = threading.Event()

    class Store:
        def setup(self, *args):
            self.owner = threading.current_thread()
            assert not self.owner.daemon
            return 0

        def put(self, key, data, pin):
            assert scenario == "drop-put" and self.owner is threading.current_thread()
            called.set()
            assert release.wait(5)
            assert data == b"frame"
            return 0

        def get(self, key):
            assert self.owner is threading.current_thread()
            called.set()
            if scenario == "drop-get":
                assert release.wait(5)
                return b""
            if scenario == "hung":
                threading.Event().wait()
            while threading.main_thread().is_alive():
                time.sleep(0.005)
            print("sdk returned", flush=True)
            return b""

        def close(self):
            assert self.owner is threading.current_thread()
            print("sdk closed", flush=True)
            closed.set()

    sys.modules["mooncake"] = ModuleType("mooncake")
    sys.modules["mooncake.store"] = sdk = ModuleType("mooncake.store")
    vars(sdk).update(
        MooncakeDistributedStore=Store,
        ReplicateConfig=SimpleNamespace,
        SoftPinAction=SimpleNamespace(ENABLE=1),
    )
    spec = {"source": 0, "target": 1, "name": "MooncakeStoreConnector", "extra": {}}
    options = {"wakeup_scope": "shutdown", "runtime_links": {"inbound": spec}}
    if scenario in ("drop-get", "drop-put"):
        if scenario == "drop-put":
            options = {"wakeup_scope": "shutdown", "runtime_links": {"outbound": spec}, "delivery_timeout_s": 0.15}
            endpoint = native.Endpoint(0, "ar", True, options, 1)
            epoch = endpoint.activate("r", "stream")
            try:
                endpoint.deliver([("r", epoch, "stream_0_0", b"frame", None)])
            except RuntimeError as exc:
                assert "quarantined" in str(exc)
            else:
                raise AssertionError("missing unresolved send")
        else:
            endpoint = native.Endpoint(1, "ar", True, options, 1)
            endpoint.register("r", "stream")
        assert called.wait(3)
        # A destructor cannot join a pending call while holding the GIL.
        sys.setswitchinterval(30)
        del endpoint
        assert not closed.is_set()
        release.set()
        assert closed.wait(3)
        print("dropped before return", flush=True)
        return
    endpoint = native.Endpoint(1, "ar", True, options, 1)

    def pump():
        try:
            endpoint.run()
        except RuntimeError as exc:
            assert "lost the Python main thread" in str(exc)
            print("pump fenced", flush=True)

    threading.Thread(target=pump, daemon=False).start()
    if scenario in ("pending", "hung"):
        endpoint.register("r", "stream")
        assert called.wait(3)
    if scenario == "hung":
        assert endpoint.close(0.03) == "quarantined"
        state = endpoint.providers()["inbound"]
        assert state["in_flight"] == 1 and not state["stopped"]
    # CPython must join the hosts, including in a multiprocessing child.
    print("main returning", flush=True)


def _child(scenario):
    if scenario != "spawn":
        _serve(scenario)
        return
    ctx = multiprocessing.get_context("spawn")
    child = ctx.Process(target=_serve, args=("idle",))
    child.start()
    child.join(6)
    if child.is_alive():
        child.kill()
        child.join(3)
    assert child.exitcode == 0


def _probe(scenario):
    import _omni_shm as native

    env = {**os.environ, "PYTHONPATH": str(Path(native.__file__).resolve().parent)}
    command = [sys.executable, "-S", str(Path(__file__).resolve()), scenario]
    with subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as child:
        try:
            output, _ = child.communicate(timeout=2 if scenario == "hung" else 10)
        except subprocess.TimeoutExpired:
            child.kill()
            output, _ = child.communicate(timeout=3)
            # A hung SDK call cannot be interrupted safely. Bounded close
            # must leave it owned until a supervisor terminates the process.
            assert scenario == "hung" and "main returning" in output and "sdk closed" not in output, output
            return
        assert scenario != "hung" and child.returncode == 0, output
        assert "Traceback" not in output and output.count("sdk closed") == 1, output
        if scenario.startswith("drop-"):
            assert "dropped before return" in output
            return
        assert "main returning" in output, output
        assert "pump fenced" in output, output
        if scenario == "pending":
            assert output.count("sdk returned") == 1, output


def test_ordered_interpreter_shutdown():
    for scenario in ("idle", "pending", "spawn", "drop-get", "drop-put", "hung"):
        _probe(scenario)
        print(sys.version.split()[0], scenario, "ok", flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        test_ordered_interpreter_shutdown()
    else:
        _child(sys.argv[1])

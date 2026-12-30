# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Process ownership and launch attestation for supervised XGMI workers."""

import multiprocessing
import os
import queue
import select
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

pytestmark = [
    pytest.mark.core_model,
    pytest.mark.cpu,
    pytest.mark.skipif(not hasattr(os, "pidfd_open"), reason="Linux pidfd support required"),
]


@pytest.fixture(autouse=True)
def native():
    if not hasattr(pytest.importorskip("_omni_shm"), "_attest_xgmi"):
        pytest.skip("build with control-zmq to test supervised XGMI")


@pytest.mark.parametrize(
    "modes",
    [
        "normal spawn_0 spawn_1 spawn_2 finalizer clean_exit external_wait",
        "pre_h_wait pre_h_no_fd pre_h_poll",
        "before_handshake before_grant owner_kill inherited_socket",
        "term sigint crash_0 crash_1",
        "stuck guard_stall",
        "broken_control",
    ],
)
def test_process_lifecycle(modes):
    result = subprocess.run(
        [sys.executable, str(Path(__file__).with_name("xgmi_probe.py")), *modes.split()],
        capture_output=True,
        text=True,
        timeout=100,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    assert result.stdout.splitlines() == [f"ok {mode}" for mode in modes.split()]


def _model(stage):
    return SimpleNamespace(
        model_stage=("thinker", "talker", "code2wav")[stage],
        worker_type="ar" if stage < 2 else "generation",
        async_chunk=True,
    )


def _config(stage):
    return SimpleNamespace(
        shutdown_timeout=1,
        model_config=_model(stage),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1, pipeline_parallel_size=1, data_parallel_size=1, numa_bind=False
        ),
    )


def _plans():
    from vllm.v1.executor import UniProcExecutor

    def replica(stage):
        links = {}
        for source in (0, 1):
            if stage in (source, source + 1):
                links["outbound" if source == stage else "inbound"] = {
                    "name": "MoriTransferEngineConnector",
                    "extra": {"backend_type": "xgmi", "experimental_read": True},
                    "source": source,
                    "target": source + 1,
                }
        return SimpleNamespace(
            stage_connector_spec={"extra": {"runtime_links": links, "wakeup_scope": "test"}},
            stage_vllm_config=_config(stage),
            launch_mode="local",
            metadata=SimpleNamespace(stage_id=stage, stage_type="llm"),
            num_replicas=1,
            replica_id=0,
            executor_class=UniProcExecutor,
        )

    return [SimpleNamespace(stage_id=i, replicas=[replica(i)]) for i in range(3)]


def _prepare(plans, *, common_device=False):
    from vllm_omni.engine.xgmi_launch import prepare_xgmi_group

    groups = {i: p.replicas for i, p in enumerate(plans)}
    return prepare_xgmi_group(plans, groups, lambda r: {0 if common_device else r.metadata.stage_id}, 100)


@pytest.mark.parametrize("fault", ["replica", "mixed", "remote", "device", "shape", "scope", "denied", "flag", "tp"])
def test_refuses_unsupported_placement_before_spawn(fault, monkeypatch):
    plans = _plans()
    first = plans[0].replicas[0]
    if fault == "replica":
        first.num_replicas = 2
    if fault == "flag":
        first.stage_connector_spec["extra"]["runtime_links"]["outbound"]["extra"].pop("experimental_read")
    if fault == "tp":
        first.stage_vllm_config.parallel_config.tensor_parallel_size = 2
    if fault == "mixed":
        first.stage_connector_spec["extra"]["runtime_links"]["outbound"]["name"] = "SharedMemoryConnector"
    if fault == "remote":
        first.launch_mode = "remote"
    if fault == "shape":
        plans.pop()
    if fault == "scope":
        first.stage_connector_spec["extra"]["wakeup_scope"] = "different"
    if fault == "denied":

        def denied(pid):
            raise PermissionError("pidfd unavailable")

        monkeypatch.setattr(os, "pidfd_open", denied)
    with pytest.raises((ValueError, PermissionError)):
        _prepare(plans, common_device=fault == "device")


def _model_stub(omni_stage_id, handshake_address, _xgmi_guard, **kwargs):
    from vllm_omni.engine import stage_engine_core_proc as module

    assert _xgmi_guard.active(omni_stage_id, "test")
    assert not multiprocessing.current_process().daemon
    path = Path(handshake_address)
    stage = omni_stage_id

    def construct(self, *args, **values):
        self.input_queue = queue.Queue()
        self.enable_fault_tolerance = False
        self.shutdown_state = module.EngineShutdownState.RUNNING

    def process(self):
        (path / f"pid-{stage}").write_text(str(os.getpid()))
        (path / f"ready-{stage}").touch()
        if stage == 0 and (path / "inject").exists():
            while not (path / "fail").exists():
                time.sleep(0.01)
            raise RuntimeError("injected exporter failure")
        self.input_queue.get(timeout=100)
        assert self.shutdown_state == module.EngineShutdownState.REQUESTED

    def shutdown(self):
        (path / f"cleanup-{stage}").touch()
        for importer in range(stage + 1, 3):
            pid = int((path / f"pid-{importer}").read_text())
            try:
                fd = os.pidfd_open(pid)
            except ProcessLookupError:
                continue
            try:
                poll = select.poll()
                poll.register(fd, select.POLLIN)
                assert poll.poll(0), f"stage {stage} cleaned up before {importer}"
            finally:
                os.close(fd)
        (path / f"clean-{stage}").touch()

    cls = module.StageEngineCoreProc
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(cls, "__init__", construct)
        patch.setattr(cls, "_handle_shutdown", lambda self: self.shutdown_state == module.EngineShutdownState.RUNNING)
        patch.setattr(cls, "_process_input_queue", process)
        patch.setattr(cls, "_maybe_publish_request_counts", lambda self: None)
        patch.setattr(cls, "_process_engine_step", lambda self: None)
        patch.setattr(cls, "_send_engine_dead", lambda self: (path / "failed").touch())
        patch.setattr(cls, "shutdown", shutdown)
        # Keep run_stage_core, its signal/drain branches and the upstream
        # run_busy_loop that raises SystemExit on a normal drain.
        try:
            cls.run_stage_core(omni_stage_id=stage, _xgmi_guard=_xgmi_guard, **kwargs)
        finally:
            # After cleanup the launcher still owns process exit. A
            # second termination signal must not bypass its native guard.
            os.kill(os.getpid(), signal.SIGTERM)
            os.kill(os.getpid(), signal.SIGINT)


@pytest.mark.parametrize("failure", [False, True])
def test_stage_manager_shutdown_reaps_in_reverse(tmp_path, monkeypatch, failure):
    from vllm.v1.executor import UniProcExecutor

    from vllm_omni.engine.stage_engine_core_proc import StageEngineCoreProc
    from vllm_omni.engine.stage_engine_core_proc_manager import StageEngineCoreProcManager

    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    monkeypatch.setattr(StageEngineCoreProc, "run_stage_core", staticmethod(_model_stub))
    if failure:
        (tmp_path / "inject").touch()
    group = _prepare(_plans())
    assert group is not None
    managers = []
    try:
        for stage in (0, 2, 1):
            manager = StageEngineCoreProcManager(
                local_engine_count=1,
                start_index=0,
                local_start_index=0,
                vllm_config=_config(stage),
                local_client=True,
                handshake_address=str(tmp_path),
                executor_class=UniProcExecutor,
                log_stats=False,
                omni_stage_id=stage,
                xgmi_group=group,
            )
            assert not hasattr(manager, "_finalizer")
            managers.append(manager)
        end = time.monotonic() + 90
        while len(list(tmp_path.glob("ready-*"))) != 3:
            assert time.monotonic() < end and not group.failure, group.failure
            time.sleep(0.02)
        if failure:
            pid = managers[1].processes[0].pid
            assert pid is not None
            os.kill(pid, signal.SIGSTOP)
            try:
                assert os.waitpid(pid, os.WUNTRACED)[0] == pid
                (tmp_path / "fail").touch()
                end = time.monotonic() + 3
                while not (tmp_path / "failed").exists():
                    assert time.monotonic() < end, group.failure
                    time.sleep(0.01)
                time.sleep(0.15)
                assert not list(tmp_path.glob("cleanup-*"))
            finally:
                os.kill(pid, signal.SIGCONT)
        managers[0].shutdown()
        assert list(group.exits.items()) == [(2, 0), (1, 0), (0, int(failure))]
        assert len(list(tmp_path.glob("clean-*"))) == 3
        for manager in managers:
            manager.monitor_engine_liveness()
            assert bool(manager.failed_proc_name) == failure
            manager.shutdown()
        with pytest.raises(RuntimeError):
            group.spawn(multiprocessing.get_context("spawn"), 0, _model_stub, {})
    finally:
        group.shutdown()


def test_supervisor_start_failure_unwinds_pidfd_and_finalizer(monkeypatch):
    from vllm_omni.engine import xgmi_launch

    saved = os.pidfd_open
    descriptors = []
    finalizers = []
    finalize = xgmi_launch.Finalize

    def opened(pid):
        descriptors.append(saved(pid))
        return descriptors[-1]

    def record(*args, **kwargs):
        finalizers.append(finalize(*args, **kwargs))
        return finalizers[-1]

    def fail(_thread):
        raise RuntimeError("thread creation failed")

    try:
        with monkeypatch.context() as patch:
            patch.setattr(xgmi_launch.os, "pidfd_open", opened)
            patch.setattr(xgmi_launch, "Finalize", record)
            patch.setattr(xgmi_launch.threading.Thread, "start", fail)
            with pytest.raises(RuntimeError, match="thread creation failed"):
                xgmi_launch.XgmiLaunchGroup("test", 5)
        assert len(descriptors) == 1
        with pytest.raises(OSError):
            os.fstat(descriptors[0])
        assert not any(f.still_active() for f in finalizers)
    finally:
        for f in finalizers:
            f.cancel()

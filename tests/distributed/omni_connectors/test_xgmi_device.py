# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Opt-in Linux process custody and XGMI SDK contract tests using CPU doubles."""

import multiprocessing
import os
import subprocess
import sys
import time
from contextlib import contextmanager, suppress
from multiprocessing.connection import Connection
from pathlib import Path

import pytest

from tests.distributed.omni_connectors import _read_double as hw
from tests.distributed.omni_connectors import test_ordered_read as device
from tests.distributed.omni_connectors import xgmi_device_probe as probe
from tests.engine import test_xgmi_launch as launch

pytestmark = [
    pytest.mark.cpu,
    pytest.mark.core_model,
    pytest.mark.skipif(not hasattr(os, "pidfd_open"), reason="Linux pidfds required"),
]


@pytest.fixture
def native():
    result = pytest.importorskip("_omni_shm")
    if getattr(result, "NATIVE_XGMI_ORDERED_API_VERSION", None) != 1:
        pytest.skip("requires native control-zmq supervised XGMI")
    return result


@pytest.fixture
def configs(native, monkeypatch):
    return _configs(monkeypatch)


def _configs(monkeypatch):
    env = hw._Fixture(hw.MORI, 17000)
    monkeypatch.setenv(hw.VARIABLE, bytes(range(32)).hex())
    for key in ("MORI_NODE_ID", "MORI_IO_XGMI_SCATTER_GATHER_THRESHOLD"):
        monkeypatch.delenv(key, raising=False)
    first, second = device._edges(env, monkeypatch)
    for edge in (first, second):
        edge["extra"].update(
            backend_type="xgmi",
            protocol="xgmi",
            sdk_hip_sha256=probe.HIP,
            memory_pool_size=probe.SIZE,
            transfer_timeout_ms=1400,
            shutdown_grace_ms=250,
        )
    plans = launch._plans()
    for plan, links in zip(
        plans, ({"outbound": first}, {"inbound": first, "outbound": second}, {"inbound": second}), strict=True
    ):
        plan.replicas[0].stage_connector_spec["extra"]["runtime_links"] = links
    return plans


def _read(conn):
    assert conn.poll(70), "worker did not respond"
    response = conn.recv()
    if isinstance(response, dict):
        assert "failure" not in response, response.get("failure")
    return response


@contextmanager
def _actors(configs, tmp_path, faults=("", "", "")):
    ctx = multiprocessing.get_context("spawn")
    group = launch._prepare(configs)
    pipes: dict[int, Connection] = {}

    def send(i, cmd, value=None):
        pipes[i].send((cmd, value))
        return _read(pipes[i])

    ready = {}
    try:
        for i in (2, 0, 1):
            pipes[i], child = ctx.Pipe()
            extra = configs[i].replicas[0].stage_connector_spec["extra"]
            with child:
                group.spawn(
                    ctx,
                    i,
                    probe.run,
                    dict(stage=i, extra=extra, conn=child, directory=tmp_path / str(i), fault=faults[i]),
                )
        for i in range(3):
            ready[i] = _read(pipes[i])
        yield ready, send
    finally:
        for i, conn in pipes.items():
            if "start" in ready.get(i, {}):
                with suppress(OSError):
                    conn.send(("quit", None))
        group.shutdown()
        for conn in pipes.values():
            conn.close()
    assert not group.failure and group.exits == {2: 0, 1: 0, 0: 0}


def _bind(ready, send):
    assert [len(info["handles"]) for info in ready.values()] == [1, 2, 1], ready
    for stage in (1, 2):
        assert "bound" not in ready[stage]["start"]["inbound"]
        assert send(stage, "authorize", ready[stage - 1]["start"]["outbound"]["bound"])


def _exposed_owner(path, report):
    # In an isolated subprocess, arm both exporters before asking the
    # test subreaper to kill us while their SDKs are still live.
    with pytest.MonkeyPatch.context() as patch, _actors(_configs(patch), path) as (ready, send):
        _bind(ready, send)
        for stage in (0, 1):
            assert send(stage, "publish") == [("delivered", None)]
            send(stage + 1, "consume")
            assert send(stage, "inspect")["outbound"]["transfer"]["retained_bytes"] == probe.SIZE
        for stage in range(3):
            assert send(stage, "park")
        report.send(("kill", [ready[i]["pid"] for i in range(3)], None))
        time.sleep(30)
        raise AssertionError("test supervisor should have died")


def test_supervisor_death_after_both_arenas_exposed(native):
    script = Path(launch.__file__).with_name("xgmi_probe.py")
    result = subprocess.run([sys.executable, str(script), "exposed"], capture_output=True, text=True, timeout=170)
    assert result.returncode == 0, result.stderr[-2400:]
    assert "ok exposed" in result.stdout.splitlines()


def test_supervised_read_retains_exposed_arenas_until_importer_exit(configs, tmp_path):
    with _actors(configs, tmp_path) as (ready, send):
        _bind(ready, send)
        for stage in (0, 1):
            assert send(stage, "another")
            assert send(stage, "publish") == [("delivered", None)]
            inbound = send(stage + 1, "consume")["inbound"]["transfer"]
            assert inbound["guards_verified"] == 1
            assert not inbound["retained_until_exit"]
        for stage in (0, 1, 2):
            result = send(stage, "finish")
            assert not result["errors"], result
            assert send(stage, "another")
            if stage == 2:
                assert result["status"] == "clean", result
            else:
                assert result["status"] == "retained_until_exit", result
                out = result["providers"]["outbound"]["transfer"]
                assert out["retained_until_exit"] and out["retained_bytes"] == probe.SIZE and not out["drained"]
                assert out["released"] == 1
                assert (True, 0, False, False) in result["handles"]
            if stage:
                assert (False, 1, True, True) in result["handles"]


@pytest.mark.parametrize(
    "faults",
    [
        ("empty", "bus", "port"),
        ("range_error", "subblock", "extent"),
        ("sentinel", "pid", "source_pin"),
        ("hip_pin", "second", "bus"),
        ("different_minor", "old", "no_hip"),
        ("no_hash", "bad_build", "override"),
    ],
)
def test_unverified_setup_never_publishes(configs, tmp_path, faults):
    with _actors(configs, tmp_path, faults) as (ready, _):
        assert all("refused" in value for value in ready.values()), ready
        for stage, fault in enumerate(faults):
            state = ready[stage]
            if fault in (
                "hip_pin",
                "source_pin",
                "subblock",
                "range_error",
                "extent",
                "different_minor",
                "old",
                "no_hip",
                "no_hash",
                "bad_build",
                "override",
            ):
                assert state["handles"] == []
            elif fault == "second":
                assert state["handles"] == [(False, 1, True, False)]


def test_success_after_deadline_is_quarantined(configs, tmp_path):
    with _actors(configs, tmp_path, ("", "near", "late")) as (ready, send):
        _bind(ready, send)
        assert send(0, "publish") == [("delivered", None)]
        assert send(1, "consume")["inbound"]["transfer"]["guards_verified"] == 1
        assert send(0, "finish")["status"] == "retained_until_exit"
        assert send(1, "publish") == [("delivered", None)]
        inbound = send(2, "consume")["inbound"]["transfer"]
        assert inbound["sdk_reads"] == 1 and inbound["guards_verified"] == 0
        assert inbound["held_entries"] == 1
        outgoing = send(1, "inspect")["outbound"]["transfer"]
        assert outgoing["released"] == 0 and outgoing["live_claims"] == 1
        assert send(2, "finish")["status"] == "quarantined"
        assert send(1, "finish")["status"] == "quarantined"


def test_unclaimed_shutdown_rolls_back_before_exposure(configs, tmp_path):
    with _actors(configs, tmp_path) as (ready, send):
        _bind(ready, send)
        assert send(0, "publish") == [("delivered", None)]
        for stage in (0, 1, 2):
            result = send(stage, "finish")
            assert result["status"] == "clean", result
            for registered, closed, finalized, _ in result["handles"]:
                assert not registered and closed == 1 and finalized
            for edge in result["providers"].values():
                assert edge["transfer"]["retained_bytes"] == 0


@pytest.mark.parametrize(
    "faults",
    [
        ("", "error", "timeout"),
        ("", "same_device", "collision"),
    ],
)
def test_unknown_status_quarantines_or_invalid_peer_fails_before_submit(configs, tmp_path, faults):
    with _actors(configs, tmp_path, faults) as (ready, send):
        _bind(ready, send)
        for stage in (2, 1):
            assert send(stage - 1, "publish") == [("delivered", None)]
            report = send(stage, "consume")["inbound"]["transfer"]
            submitted = faults[stage] in ("error", "timeout")
            assert report["sdk_reads"] == int(submitted)
            assert report["guards_verified"] == 0 and report["held_entries"] == 1
            upper = send(stage - 1, "inspect")["outbound"]["transfer"]
            assert upper["retained_bytes"] == probe.SIZE
            if submitted:
                assert upper["released"] == 0 and upper["live_claims"] == 1
        for stage in (2, 1, 0):
            result = send(stage, "finish")
            if stage:
                assert result["status"] == "quarantined", result
            assert all(h == (True, 0, False, False) for h in result["handles"]), result


def test_deploy_projection_requires_supervisor(native, monkeypatch):
    from vllm_omni.distributed.omni_connectors.utils.ordered import check_peer_links
    from vllm_omni.engine.stage_init_utils import get_stage_connector_spec, load_omni_transfer_config_for_model

    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", "rust_full")
    for field, value in {
        "MORI_VERSION": "0.0.1",
        "PYBINDS_SHA256": "1" * 64,
        "IO_SHA256": "2" * 64,
        "APPLICATION_SHA256": "3" * 64,
        "HIP_SHA256": probe.HIP,
    }.items():
        monkeypatch.setenv("OMNI_XGMI_" + field, value)
    spec = Path(__file__).resolve().parents[3] / "rust/examples/qwen3_omni_moe_mori_xgmi.yaml"
    config = load_omni_transfer_config_for_model("test", str(spec), "test")
    plans = launch._plans()
    reports = []
    for i, plan in enumerate(plans):
        declared = get_stage_connector_spec(config, i, True)
        plan.replicas[0].stage_connector_spec = declared
        extra = declared["extra"]
        reports.append(native.describe_runtime_links(i, "test", extra["runtime_links"]))
        with pytest.raises(RuntimeError, match="supervision"):
            native.Endpoint(i, "ar" if i < 2 else "generation", True, extra, 4)
    check_peer_links(reports)
    group = launch._prepare(plans)
    assert group
    group.shutdown()


def test_unguarded_profiles_cannot_open_xgmi(configs, native):
    from copy import deepcopy

    plan = configs[1].replicas[0].stage_connector_spec["extra"]
    for option in (
        {"memory_pool_size": (13 << 20)},
        {"receiver_host": "127.0.0.2"},
        {"memory_pool_device": "cuda:1"},
        {"protocol": "rdma"},
        {"sdk_hip_sha256": "missing"},
        {"xgmi_num_streams": 0},
    ):
        bad = deepcopy(plan["runtime_links"])
        bad["inbound"]["extra"].update(option)
        with pytest.raises(ValueError):
            native.describe_runtime_links(1, "test", bad)
    incomplete = deepcopy(plan)
    del incomplete["runtime_links"]["inbound"]
    with pytest.raises(ValueError, match="supervised"):
        native.describe_runtime_links(1, "test", incomplete["runtime_links"])
    with pytest.raises(ValueError, match="streaming"):
        native.Endpoint(1, "ar", False, plan, 4)
    direct = hw._Fixture(hw.MORI, 17000).options(True, protocol="xgmi", backend_type="xgmi")
    with pytest.raises(ValueError):
        native.NativeEndpoint(hw.MORI, direct)

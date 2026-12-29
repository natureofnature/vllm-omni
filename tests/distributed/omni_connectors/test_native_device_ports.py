# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Rank and role projection at the native KV endpoint creation boundary."""

import socket
from contextlib import ExitStack
from types import SimpleNamespace

import pytest
import torch

from tests.distributed.omni_connectors import test_native_kv_transfer as kv
from tests.distributed.omni_connectors import test_native_nixl as nixl
from tests.helpers.runtime import get_open_port
from vllm_omni.distributed.omni_connectors import ConnectorSpec, OmniConnectorFactory, native_kv
from vllm_omni.distributed.omni_connectors.utils.config import OmniTransferConfig
from vllm_omni.distributed.omni_connectors.utils.initialization import (
    compute_connector_zmq_port,
    resolve_omni_kv_config_for_stage,
)

pytestmark = [pytest.mark.cpu, pytest.mark.core_model]
sdk = nixl.sdk


def _cfg(send, source=2, target=4, **extra):
    extra.setdefault("metadata_query_timeout_ms", 500)
    return {
        "stage_id": 3 if send else 5,
        "omni_from_stage": "3",
        "omni_to_stage": "5",
        "need_send_cache": send,
        "need_recv_cache": not send,
        "rank_mapping": {"from_tp": source, "to_tp": target},
        "connector_config": dict(type="NixlConnector", implementation="rust", host=nixl.HOST, **extra),
    }


def _groups(size, rank):
    return {"tp": SimpleNamespace(world_size=size, rank_in_group=rank)}


def _project(cfg, groups, replica=0):
    import _omni_shm

    extra = {k: v for k, v in cfg["connector_config"].items() if k != "type"}
    return _omni_shm.KVTransfer.endpoint_config(cfg, groups, extra, replica)


def _advertised(cfg, replica):
    from vllm_omni.engine.stage_engine_core_client import StageEngineCoreClientBase

    client = StageEngineCoreClientBase.__new__(StageEngineCoreClientBase)
    client._omni_kv_config = cfg
    client._kv_sender_initialized = False
    client._kv_sender_info = None
    client._kv_sender_host = None
    client.client_addresses = {}
    client.stage_id = cfg["stage_id"]
    client.replica_id = replica
    client._initialize_kv_sender_endpoint()
    return client.get_kv_sender_info()


def _free_base(source, replica):
    for _ in range(32):
        port = get_open_port()
        base = port - 100 - 3 - replica * 1024
        if base < 1024 or port + (source - 1) * 16 > 65535:
            continue
        try:
            with ExitStack() as stack:
                for rank in range(source):
                    listener = stack.enter_context(socket.socket())
                    listener.bind((nixl.HOST, port + rank * 16))
                return base
        except OSError:
            continue
    raise AssertionError("could not find free TP source ports")


def _exercise_nixl_sessions(monkeypatch, source, target, explicit, role):
    """Use the deployed endpoint factory. Only the TP control collective is local."""
    replica = 1
    base = _free_base(source, replica)
    monkeypatch.setenv(kv.ENV, "rust_full")
    monkeypatch.setenv("VLLM_OMNI_REPLICA_ID", str(replica))
    monkeypatch.setenv("OMNI_TEST_KV_BASE", str(base))
    extra = dict(zmq_port="${OMNI_TEST_KV_BASE}" if explicit else base, metadata_query_timeout_ms=2000)
    if role is not None:
        extra["role"] = role
    tx_cfg = _cfg(True, source, target, **extra)
    advertised = _advertised(tx_cfg, replica)
    assert advertised == {"host": nixl.HOST, "zmq_port": base + 100 + 3 + replica * 1024}
    if role == "sender":
        extra["role"] = "receiver"
    if explicit:
        extra.update(sender_host=advertised["host"], sender_zmq_port=advertised["zmq_port"])
    rx_cfg = _cfg(False, source, target, **extra)
    rx_cfg["recv_timeout"] = 10
    endpoints = []
    with ExitStack() as stack:

        def open_sessions(size, cfg):
            managers = []
            for group in kv._groups(size):
                monkeypatch.setattr(native_kv, "_groups", lambda group=group: {"tp": group})
                manager = native_kv.open_native_kv(cfg, None)
                stack.callback(manager.close)
                endpoints.append(manager.connector)
                managers.append(manager)
            return managers

        senders = open_sessions(source, tx_cfg)
        receivers = open_sessions(target, rx_cfg)
        ports = [tx.connector.get_connection_info()["zmq_port"] for tx in senders]
        assert ports == [advertised["zmq_port"] + 16 * rank for rank in range(source)]
        for rx in receivers:
            assert rx.connector.get_connection_info()["zmq_port"] is None
            if not explicit:
                rx.update_sender_info({3: advertised}, sender_stage_id=3)
        kv._parallel(senders, lambda rank, sender: kv._send(sender, offset=100 * rank))
        whole = torch.cat([kv._expected(rank * 100) for rank in range(source)], dim=1)
        for rank, rx in enumerate(receivers):
            req = kv._req()
            assert rx.receive_multi_kv_cache(req)
            torch.testing.assert_close(req.past_key_values.key_cache[0], whole.chunk(target, dim=1)[rank])
    assert all(ep.drain(timeout=3) for ep in endpoints)
    return ports


@pytest.mark.parametrize("source,target", [(2, 4), (4, 2)])
@pytest.mark.parametrize("explicit,role", [(False, None), (False, "auto"), (True, "sender")])
def test_nixl_sender_advertisement_and_session_routing(sdk, monkeypatch, source, target, explicit, role):
    _exercise_nixl_sessions(monkeypatch, source, target, explicit, role)
    assert not any(agent.registered for agent in sdk.agents)


@pytest.mark.parametrize("source,target", [(1, 1), (1, 4), (4, 1), (4, 2), (2, 4)])
def test_kv_sender_projection_matches_reference_across_ranks(sdk, monkeypatch, source, target):
    monkeypatch.setenv("OMNI_TEST_KV_BASE", "31000")
    cfg = _cfg(True, source, target, zmq_port="${OMNI_TEST_KV_BASE}")
    ports = set()
    for replica in (0, 1, 2):
        for rank in range(source):
            projected = _project(cfg, _groups(source, rank), replica)
            expected = compute_connector_zmq_port(
                31000, purpose="kv_transfer", from_stage=3, local_rank=rank, replica_id=replica
            )
            assert projected["role"] == "sender"
            assert (projected["stage_id"], projected["from_stage"], projected["to_stage"]) == (3, 3, 5)
            assert projected["zmq_port"] == expected
            assert expected not in ports
            ports.add(expected)
    assert cfg["connector_config"]["zmq_port"] == "${OMNI_TEST_KV_BASE}"
    assert "role" not in cfg["connector_config"] and not sdk.agents


def test_receiver_never_binds_the_producer_and_supports_explicit_peers(sdk):
    port = get_open_port()
    base = port - 100 - 3 - 16 - 1024
    tx_cfg = _project(_cfg(True, zmq_port=base), _groups(2, 1), replica=1)
    rx_cfg = _project(_cfg(False, zmq_port=base), _groups(4, 2), replica=1)
    assert rx_cfg["role"] == "receiver"
    assert not {"sender_host", "zmq_port", "sender_zmq_port"}.intersection(rx_cfg)
    explicit = _project(
        _cfg(False, zmq_port=base, sender_host=nixl.HOST, sender_zmq_port=port), _groups(4, 3), replica=1
    )
    assert explicit["sender_zmq_port"] == port
    with OmniConnectorFactory.create_connector(ConnectorSpec("NixlConnector", tx_cfg)) as tx:
        assert tx.get_connection_info()["zmq_port"] == port
        for i, extra in enumerate((rx_cfg, explicit)):
            with OmniConnectorFactory.create_connector(ConnectorSpec("NixlConnector", extra)) as rx:
                assert rx.get_connection_info()["zmq_port"] is None
                key = f"kv-{i}"
                _, _, receipt = tx.put("3", "5", key, torch.arange(2))
                assert rx.get("3", "5", key, receipt if i == 0 else None)[0].tolist() == [0, 1]
    assert not any(a.registered for a in sdk.agents)


@pytest.mark.parametrize("send", [True, False])
@pytest.mark.parametrize("role", [None, "auto", "explicit"])
def test_payload_only_projects_fixed_and_dynamic_ports(sdk, monkeypatch, send, role):
    extra = {"zmq_port": 0}
    if role:
        extra["role"] = ("sender" if send else "receiver") if role == "explicit" else role
    cfg = _cfg(send, source=1, target=1, **extra)
    cfg.update(need_send_cache=False, need_recv_cache=False)
    groups = _groups(1, 0)
    projected = _project(cfg, groups, replica=4)
    assert projected["role"] == ("sender" if send else "receiver")
    if send:
        assert projected["zmq_port"] == 0
    else:
        assert "zmq_port" not in projected and "sender_host" not in projected

    monkeypatch.setenv(kv.ENV, "rust_full")
    monkeypatch.setenv("VLLM_OMNI_REPLICA_ID", "1")
    base = _free_base(1, 1)
    monkeypatch.setenv("OMNI_TEST_KV_BASE", str(base))
    cfg["connector_config"]["zmq_port"] = "${OMNI_TEST_KV_BASE}"
    monkeypatch.setattr(native_kv, "_groups", lambda: groups)
    manager = native_kv.open_native_kv(cfg, None)
    try:
        info = manager.connector.get_connection_info()
        assert info["zmq_port"] == (base + 100 + 3 + 1024 if send else None)
        monkeypatch.setattr(native_kv, "_groups", lambda: {"world": kv._groups(2)[1]})
        follower = native_kv.open_native_kv(cfg, None)
        try:
            assert follower.connector is None
        finally:
            follower.close()
    finally:
        manager.close()


@pytest.mark.parametrize("role", [None, "auto"])
def test_graph_resolves_native_role_before_advertising(sdk, role):
    extra = {"implementation": "rust", "host": nixl.HOST, "zmq_port": 31000}
    if role:
        extra["role"] = role
    spec = ConnectorSpec("NixlConnector", extra)
    graph = OmniTransferConfig({("3", "5"): spec})
    for stage, expected in [(3, "sender"), (5, "receiver")]:
        connector, source, target = resolve_omni_kv_config_for_stage(graph, stage)
        assert (connector["role"], source, target) == (expected, "3", "5")
        if stage == 3:
            cfg = _cfg(True)
            cfg["connector_config"] = connector
            assert _advertised(cfg, 1)["zmq_port"] == 32127
    assert extra.get("role") == role
    extra["implementation"] = "python"
    connector, _, _ = resolve_omni_kv_config_for_stage(graph, 3)
    assert connector["role"] == (role or "sender")


def test_payload_only_shared_base_separates_roles_stages_and_replicas(sdk):
    import _omni_shm

    base = 31000
    ports = set()
    for replica in (0, 1, 2):
        for stage in (3, 5):
            cfg = _cfg(True, source=1, target=1, zmq_port=base, role="auto")
            cfg.update(stage_id=stage, omni_from_stage=str(stage), omni_to_stage=str(stage + 1), need_send_cache=False)
            payload = _project(cfg, _groups(1, 0), replica)
            expected = compute_connector_zmq_port(base, purpose="kv_transfer", from_stage=stage, replica_id=replica)
            assert payload["zmq_port"] == expected
            for purpose in ("request_forwarding", "orchestrator"):
                spec = _omni_shm.resolve_native_spec(
                    "NixlConnector",
                    {"zmq_port": base},
                    stage_id=stage,
                    role="sender",
                    from_stage=stage,
                    to_stage=stage + 1,
                    purpose=purpose,
                    replica_id=replica,
                )
                assert spec["zmq_port"] == compute_connector_zmq_port(
                    base, purpose=purpose, from_stage=stage, replica_id=replica
                )
                ports.add(spec["zmq_port"])
            ports.add(expected)
    assert len(ports) == 3 * 2 * 3


def test_cache_sender_default_port_reaches_client_and_worker(sdk):
    cfg = _cfg(True, role="auto")
    assert _advertised(cfg, 1)["zmq_port"] == _project(cfg, _groups(2, 0), replica=1)["zmq_port"] == 51178


@pytest.mark.parametrize(
    "cfg,groups",
    [
        (_cfg(True, zmq_port=0), _groups(2, 0)),
        (_cfg(True, zmq_port=65432), _groups(2, 0)),  # rank zero fits but rank one overflows
        (_cfg(True, role="receiver"), _groups(2, 0)),
        (_cfg(True, source=65, target=1), _groups(65, 0)),
        (_cfg(True, source=2, target=3), _groups(2, 0)),
        (_cfg(True), _groups(4, 1)),
    ],
)
def test_bad_native_transfer_route_rejected_before_open(sdk, cfg, groups):
    with pytest.raises(ValueError):
        _project(cfg, groups)
    assert not sdk.agents


def test_open_native_kv_resolves_actual_group_before_factory(sdk, monkeypatch):
    cfg = _cfg(True, zmq_port=32000)
    monkeypatch.setenv("VLLM_OMNI_REPLICA_ID", "2")
    monkeypatch.setattr(native_kv, "_groups", lambda: _groups(2, 1))

    class ObservedEndpointError(RuntimeError):
        pass

    def observe(spec):
        assert spec.name == "NixlConnector"
        assert spec.extra["role"] == "sender" and spec.extra["zmq_port"] == 32000 + 100 + 3 + 16 + 2048
        raise ObservedEndpointError

    monkeypatch.setattr(OmniConnectorFactory, "create_connector", observe)
    with pytest.raises(ObservedEndpointError):
        native_kv.open_native_kv(cfg, None)
    assert not sdk.agents

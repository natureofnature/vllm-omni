# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Physical routing and identity checks under the actual rust_full stage boundary."""

import copy
import threading
import uuid
from contextlib import ExitStack
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from tests.distributed.omni_connectors.test_native_stores import _SDK, MC, YR
from tests.worker.test_rust_full import _config, _exercise_three_stages, _plane, _until
from vllm_omni.distributed.omni_connectors.utils.initialization import load_omni_transfer_config
from vllm_omni.engine.stage_init_utils import get_stage_connector_spec
from vllm_omni.worker import rust_full

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
SHM = "SharedMemoryConnector"


@pytest.fixture(autouse=True)
def native(monkeypatch):
    native = pytest.importorskip("_omni_shm")
    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", "rust_full")
    monkeypatch.delenv("VLLM_OMNI_CONNECTOR_TRIPWIRES", raising=False)
    return native


@pytest.fixture
def clients(monkeypatch):
    mc, yr = _SDK(), _SDK()
    mc.install(monkeypatch, MC)
    yr.install(monkeypatch, YR)
    yield mc, yr
    mc.resume.set()
    yr.resume.set()


def _deployment(first=MC, second=YR, streaming=True):
    scope = uuid.uuid4().hex

    def edge(name, i):
        extra = {"codec_chunk_frames": 1, "delivery_timeout_s": i + 2, "wakeup_scope": None}
        if name == SHM:
            extra["atomic_chunk_shm"] = True
        return {"name": name, "extra": extra}

    raw: dict[str, Any] = {
        "connectors": {"first": edge(first, 0), "second": edge(second, 1)},
        "stages": [
            {"stage_id": 0, "output_connectors": {"to_stage_1": "first"}},
            {
                "stage_id": 1,
                "input_connectors": {"from_stage_0": "first"},
                "output_connectors": {"to_stage_2": "second"},
            },
            {"stage_id": 2, "input_connectors": {"from_stage_1": "second"}},
        ],
    }
    transfer = load_omni_transfer_config(config_dict=raw, deployment_scope=scope)
    configs = []
    for stage in range(3):
        cfg = _config(stage, scope, streaming=streaming)
        spec = get_stage_connector_spec(transfer, stage, streaming)
        spec["extra"]["stage_id"] = stage
        cfg.model_config.stage_connector_config = spec
        configs.append(cfg)
    assert raw["connectors"]["first"]["extra"]["wakeup_scope"] is None
    return configs


def _extra(cfg):
    return cfg.model_config.stage_connector_config["extra"]


def _paired(first, second, reverse=False, name=MC):
    raw = {
        "connectors": {"tx": {"name": name, "extra": first}},
        "stages": [
            {"stage_id": 0, "output_connectors": {"to_stage_1": "tx"}},
            {"stage_id": 1, "input_connectors": {"from_stage_0": {"name": name, "extra": second}}},
        ][:: -1 if reverse else 1],
    }
    return load_omni_transfer_config(config_dict=raw, deployment_scope="deployment")


@pytest.mark.parametrize("reverse", [True, False])
@pytest.mark.parametrize(
    "name,left,right",
    [
        (MC, {}, {"master": "127.0.0.1:50051"}),
        (MC, {"role": "sender", "stage_id": 0}, {"role": "receiver", "stage_id": 1}),
        (YR, {"port": "35001"}, {"request_timeout_ms": 0}),
        (SHM, {}, {"atomic_chunk_shm": False}),
    ],
)
def test_named_and_inline_declarations_share_typed_defaults(reverse, name, left, right):
    transfer = _paired({**left, "wakeup_scope": "chosen"}, right, reverse, name)
    edge = transfer.connectors["0", "1"]
    assert edge.extra["wakeup_scope"] == "chosen" and "role" not in edge.extra and "stage_id" not in edge.extra
    assert get_stage_connector_spec(transfer, 0, True)["extra"]["role"] == "sender"
    assert get_stage_connector_spec(transfer, 1, True)["extra"]["role"] == "receiver"


@pytest.mark.parametrize("reverse", [True, False])
def test_legacy_yuanrong_client_opens_with_either_order_of_default_requests(native, monkeypatch, reverse):
    sdk = _SDK()
    sdk.install(monkeypatch, YR, modern=False)
    transfer = _paired({"port": "35001"}, {"request_timeout_ms": 0}, reverse, YR)
    spec = get_stage_connector_spec(transfer, 1, True)
    # Also exercise the worker's own normalization of a direct zero.
    spec["extra"]["runtime_links"]["inbound"]["extra"]["request_timeout_ms"] = 0
    endpoint = native.Endpoint(1, "ar", True, spec["extra"], 1)
    assert endpoint.close() == "clean"
    assert sdk.setups == [(("127.0.0.1", 35001), {})]


@pytest.mark.parametrize("reverse", [True, False])
@pytest.mark.parametrize("name", [MC, YR, SHM])
def test_one_sided_transport_and_policy_options_survive_either_declaration_order(reverse, name):
    left = {"delivery_timeout_s": 10, "max_send_retries": 4, "rust_send_slots": 3}
    right = {"rust_recv_slots": 12, "codec_chunk_frames": 2}
    transfer = _paired(left, right, reverse, name)
    for stage in (0, 1):
        options = get_stage_connector_spec(transfer, stage, True)["extra"]
        for key, value in (left | right).items():
            assert options[key] == value


@pytest.mark.parametrize("reverse", [True, False])
@pytest.mark.parametrize(
    "key",
    ["delivery_timeout_s", "max_send_retries", "rust_send_slots", "rust_recv_slots", "codec_chunk_frames", "wakeups"],
)
def test_conflicting_transport_or_policy_options_are_not_order_dependent(reverse, key):
    with pytest.raises(ValueError):
        _paired({key: 5}, {key: 90}, reverse)


@pytest.mark.parametrize("reverse", [True, False])
@pytest.mark.parametrize(
    "name,left,right",
    [
        (MC, {}, {"master": "other:50051"}),
        (MC, {}, {"rdma": "mlx5_1"}),
        (MC, {}, {"localbuf": 1024}),
        (MC, {"password": "sentinel"}, {}),
        (MC, {"token": "sentinel"}, {"token": "another"}),
        (
            MC,
            {"metadata_server": "http://u:sentinel@host/metadata"},
            {"metadata_server": "http://u:other@host/metadata"},
        ),
        (
            MC,
            {"metadata_server": "http://host/metadata?sig=sentinel"},
            {"metadata_server": "http://host/metadata?sig=other"},
        ),
        (YR, {}, {"port": 9000}),
        (YR, {}, {"port": "sentinel"}),
        (YR, {}, {"request_timeout_ms": 500}),
        (YR, {"wakeup_scope": "a"}, {"wakeup_scope": "b"}),
        (SHM, {}, {"atomic_chunk_shm": True}),
        (SHM, {"wakeups": True}, {"wakeups": False}),
    ],
)
def test_conflicting_shared_or_local_settings_never_collapse(reverse, name, left, right, clients):
    with pytest.raises(ValueError) as exc:
        _paired(left, right, reverse, name)
    assert "sentinel" not in str(exc.value)
    assert all(not sdk.setups for sdk in clients)


@pytest.mark.parametrize("sender", [True, False])
def test_declaration_alias_cannot_hide_a_duplicate_before_collapse(sender):
    key = "to_stage_1" if sender else "from_stage_0"
    stage = {
        "stage_id": 0 if sender else 1,
        "output_connectors" if sender else "input_connectors": {key: {"name": MC}, str(int(sender)): {"name": MC}},
    }
    with pytest.raises(ValueError, match="same side"):
        load_omni_transfer_config(config_dict={"stages": [stage]})


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_reference_deployment_keeps_legacy_merge(monkeypatch, backend):
    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", backend)
    transfer = _paired({"master": "one"}, {"master": "other"})
    assert transfer.connectors["0", "1"].extra == {"master": "one"}


@pytest.mark.parametrize("streaming", [True, False])
@pytest.mark.parametrize("first,second", [(MC, YR), (YR, MC), (MC, SHM), (SHM, YR)])
def test_real_three_stage_processor_stack_routes_both_edges(clients, first, second, streaming):
    configs = _deployment(first, second, streaming)
    assert _extra(configs[1])["delivery_timeout_s"] == 3
    reports = _exercise_three_stages(configs, streaming)
    for source, name in enumerate((first, second)):
        tx = reports[source]["providers"]["outbound"]
        rx = reports[source + 1]["providers"]["inbound"]
        assert tx["name"] == rx["name"] == name
        assert tx["shared_sha256"] == rx["shared_sha256"]
        if name != SHM:
            assert tx["sdk_calls"] == reports[source]["endpoint"]["sent"] > 0
            assert rx["successes"] == reports[source + 1]["endpoint"]["received"]


def test_pure_shm_uses_original_constructor_and_python_ignores_ordered_projection(monkeypatch):
    assert all("runtime_links" not in _extra(c) for c in _deployment(SHM, SHM))
    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", "python")
    assert all("runtime_links" not in _extra(c) for c in _deployment())


@pytest.mark.parametrize("case", ["missing", "unknown", "wrong-edge", "role", "extra", "mixed", "unsupported"])
def test_invalid_provider_topology_rejected_before_any_client_starts(clients, case):
    cfg = _deployment()[1]
    links = _extra(cfg)["runtime_links"]
    if case == "missing":
        del links["outbound"]
    elif case == "unknown":
        links["outbound"]["name"] = "NoProvider"
    elif case == "wrong-edge":
        links["outbound"]["target"] = 5
    elif case == "role":
        links["inbound"]["extra"]["role"] = "sender"
    elif case == "extra":
        links["extra"] = links["outbound"]
    elif case == "mixed":
        links["outbound"]["extra"]["implementation"] = "python"
    else:
        links["outbound"]["extra"]["atomic_chunk_shm"] = True
    with pytest.raises(ValueError):
        rust_full.RustFullDataPlane(cfg, cfg.model_config)
    assert all(not sdk.setups for sdk in clients)


def test_effective_provider_settings_compare_shared_and_local_identity(native, clients):
    scope = uuid.uuid4().hex

    def describe(**options):
        edge = {"name": MC, "source": 0, "target": 1, "extra": options}
        return native.describe_runtime_links(0, scope, {"outbound": edge})["outbound"]

    default = describe()
    assert describe(master="127.0.0.1:50051") == default
    other = describe(host="192.0.2.1", rdma="mlx5_1")
    assert other["local_sha256"] != default["local_sha256"]
    assert other["shared_sha256"] == default["shared_sha256"]
    assert describe(master="127.0.0.1:4567")["shared_sha256"] != default["shared_sha256"]
    a = describe(metadata_server="http://user:sample@localhost/path?key=example")
    b = describe(metadata_server="http://user:another@localhost/path?key=changed")
    assert a == b and a["credentials_present"] and "sample" not in repr(a)
    assert describe(metadata_server="http://user:a%2Fb%3Fc%23d%40e@localhost/path") == a
    assert describe(metadata_server="http://u:!$&'()*+,;=:a%20b@localhost/path") == a
    assert describe(metadata_server="http://u:p@[::1]:8080/metadata")["credentials_present"]
    for malformed in ("u:a/b@host", "u:a?b@host", "u:a#b@host", "a/path@v1", "b/path@v1", "u:p@a@b"):
        with pytest.raises(ValueError, match="ambiguous provider address") as exc:
            describe(metadata_server="http://" + malformed)
        assert malformed not in str(exc.value)
    for address in ("service-0.example", "service-1.example"):
        options = {"metadata_server": f"http://{address}/tenant/@team"}
        spec = {"source": 0, "target": 1, "name": MC, "extra": options}
        with pytest.raises(ValueError, match="ambiguous provider address"):
            native.Endpoint(0, "ar", True, {"wakeup_scope": scope, "runtime_links": {"outbound": spec}}, 1)
    assert all(not sdk.setups for sdk in clients)


@pytest.mark.parametrize(
    "address",
    [
        "u:p%ZZ@host",
        "u:p%2@host",
        "u:p%@host",
        "u:a b@host",
        "u:p\\x@host",
        "u:p@",
        "u:p@:80",
        "u:p@ host",
        "u:p@[bad]",
        "u:p@host:99999",
    ],
)
def test_invalid_userinfo_or_missing_host_is_rejected_before_sdk_startup(native, clients, address):
    options = {"metadata_server": f"https://{address}/path"}
    edge = {"source": 0, "target": 1, "name": MC, "extra": options}
    extra = {"wakeup_scope": uuid.uuid4().hex, "runtime_links": {"outbound": edge}}
    with pytest.raises(ValueError, match="invalid provider address") as exc:
        native.Endpoint(0, "ar", True, extra, 1)
    assert address not in str(exc.value) and all(not sdk.setups for sdk in clients)


@pytest.mark.parametrize("first,second", [(MC, SHM), (SHM, YR), (MC, YR)])
async def test_registration_checks_model_worker_and_peer_routing(clients, first, second):
    configs = _deployment(first, second)
    with ExitStack() as stack:
        pools = []
        for stage, cfg in enumerate(configs):
            plane = _plane(cfg, stack)
            plane.set_omni_connector_output_sink(lambda output: None)
            pools.append(
                SimpleNamespace(
                    stage_vllm_config=cfg,
                    stage_type="llm",
                    stage_client=SimpleNamespace(
                        engine_input_source=[stage - 1] if stage else [], custom_process_input_func=None
                    ),
                    live_replica_ids=lambda: [0],
                    collective_rpc=AsyncMock(return_value=[plane.coverage()]),
                )
            )
        verify = rust_full.verify_rust_full_stages
        await verify(pools)
        report = pools[1].collective_rpc.return_value[0]
        current = copy.deepcopy(report["providers"])
        for field, value in (("failed", 1), ("stopped", 1), ("name", "wrong"), ("local_sha256", "wrong")):
            if second == SHM and field in ("failed", "stopped"):
                continue
            report["providers"]["outbound"][field] = value
            with pytest.raises(RuntimeError, match="provider|host"):
                await verify(pools)
            report["providers"] = copy.deepcopy(current)
        # Even when the engine and worker agree locally, both physical
        # peers have to name the same store.
        settings = _extra(configs[1])["runtime_links"]["outbound"]["extra"]
        if second == SHM:
            settings["atomic_chunk_shm"] = False
        else:
            settings["port"] = 49001
        changed = _plane(configs[1], stack)
        changed.set_omni_connector_output_sink(lambda output: None)
        pools[1].collective_rpc.return_value = [changed.coverage()]
        with pytest.raises(RuntimeError, match="provider mismatch"):
            await verify(pools)


def test_idle_producer_exits_when_receiver_loses_sdk(clients):
    mc, _ = clients
    cfg = _deployment()[1]
    plane = rust_full.RustFullDataPlane(cfg, cfg.model_config)
    plane.start()
    try:
        mc.fail_reads = 1
        plane._endpoint.register("r", "r")
        _until(lambda: not any(t.is_alive() for t in plane._threads))
        with pytest.raises(RuntimeError, match="cleanly"):
            plane.close()
        _until(lambda: plane.stopped)
        assert not plane.pumps_alive()
    finally:
        if not plane.stopped:
            plane.close()


def test_main_thread_shutdown_unparks_both_worker_pumps(monkeypatch, clients):
    gone = threading.Event()
    monkeypatch.setattr(threading, "main_thread", lambda: SimpleNamespace(is_alive=lambda: not gone.is_set()))
    cfg = _deployment()[1]
    plane = rust_full.RustFullDataPlane(cfg, cfg.model_config)
    plane.start()
    try:
        gone.set()
        _until(lambda: not any(t.is_alive() for t in plane._threads))
        with pytest.raises(RuntimeError, match="cleanly"):
            plane.close()
        assert plane.stopped and not plane.pumps_alive()
        assert all(p["joined"] for p in plane._endpoint.providers().values())
    finally:
        if not plane.stopped:
            plane.close()


def test_blocked_sdk_stop_requires_join_before_worker_can_be_released(monkeypatch, clients):
    mc, _ = clients
    mc.block_read = True
    monkeypatch.setattr(rust_full, "_SHUTDOWN_S", 0.15)
    cfg = _deployment()[1]
    plane = rust_full.RustFullDataPlane(cfg, cfg.model_config)
    plane.start()
    try:
        plane._endpoint.register("r", "r")
        assert mc.entered.wait(2)
        plane._endpoint.quarantine("prior failure")
        with pytest.raises(RuntimeError, match="unjoined SDK host"):
            plane.close()
        assert not plane.stopped and plane.pumps_alive()
        assert not plane._endpoint.providers()["inbound"]["joined"]
    finally:
        mc.resume.set()
        with pytest.raises(RuntimeError, match="cleanly"):
            plane.close()
    assert plane.stopped and not plane.pumps_alive()
    assert plane._endpoint.providers()["inbound"]["joined"] == 1

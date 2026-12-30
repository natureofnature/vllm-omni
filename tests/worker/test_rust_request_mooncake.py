# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Same-host Hunyuan KV prefix with a distinct Mooncake engine per rank."""

import socket
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
import torch
import yaml

from tests.distributed.omni_connectors import test_native_mooncake_transfer as mc
from tests.worker import test_rust_request_cache as cache
from vllm_omni.worker.mixins import OmniWorkerMixin
from vllm_omni.worker.rust_full import verify_rust_full_stages

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]
sdk = mc.sdk
native = cache.native


def _ports():
    for _ in range(64):
        with ExitStack() as stack:
            first, second = mc._ports()
            if max(first, second) > 65519 or abs(first - second) == 16:
                continue
            try:
                for port in (first, first + 16, second, second + 16):
                    stack.enter_context(socket.socket()).bind((mc.HOST, port))
            except OSError:
                continue
            return first - 100, second
    raise AssertionError("cannot reserve distinct local KV contacts")


def _settings():
    base, callback = _ports()
    return dict(
        implementation="rust",
        protocol="tcp",
        memory_pool_device="cpu",
        host=mc.HOST,
        receiver_host=mc.HOST,
        zmq_port=base,
        receiver_zmq_port=callback,
        memory_pool_size=2 << 20,
        transfer_timeout_ms=4000,
        control_timeout_ms=500,
        paired_kv_layout=dict(version=1, layers=1, heads_per_rank=4, head_dim=2, dtype="float32", max_tokens=128),
    )


def _path(tmp_path, options):
    path = Path(cache._overlay(tmp_path, 2, mc.NAME))
    data = yaml.safe_load(path.read_text())
    data["connectors"]["kv"]["extra"] = options
    path.write_text(yaml.safe_dump(data))
    return str(path)


def _deploy(tmp_path, native, monkeypatch, stack, options):
    import vllm.distributed

    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", "rust_full")
    monkeypatch.setattr("vllm.distributed.parallel_state.get_world_group", lambda: vllm.distributed.get_tp_group())
    d = cache._deploy(cache.HY, monkeypatch, stack, native, path=_path(tmp_path, options))
    original = d.clients[0].collective_rpc_async

    async def rpc(*, method, timeout, args, kwargs):
        if method == "authorize_native_cache_pair":
            return [OmniWorkerMixin.authorize_native_cache_pair(worker, *args) for worker in d.source]
        return await original(method=method, timeout=timeout, args=args, kwargs=kwargs)

    d.clients[0].collective_rpc_async = rpc
    return d


@pytest.mark.asyncio
async def test_paired_hunyuan_prefix(sdk, native, tmp_path, monkeypatch):
    options = _settings()
    with ExitStack() as stack:
        d = _deploy(tmp_path, native, monkeypatch, stack, options)
        await verify_rust_full_stages(d.orch.stage_pools, local_stages=d.stages)
        assert len(sdk.engines) == 4
        for rank in range(2):
            assert d.senders[rank].request_report()["contact"]["zmq_port"] == options["zmq_port"] + 100 + rank * 16
            assert d.receivers[rank].request_report()["contact"]["zmq_port"] == options["receiver_zmq_port"] + rank * 16
        (request,) = await cache._admit(d)
        cache._send(d, request, 8, monkeypatch, include_unused_layer=False)
        for tx in d.senders:
            stats = tx.connector.health()
            assert stats["puts"] == 1
            assert stats["bytes_transferred"] == stats["payload_bytes"] > 0
        sample = await cache._handoff(d, cache.HY)
        requests = [deepcopy(sample) for _ in d.receivers]
        cache.kv._distributed(d.receivers, requests)
        for rank, req in enumerate(requests):
            torch.testing.assert_close(req.past_key_values.key_cache[0], cache.kv._expected(8 + rank))
            torch.testing.assert_close(req.past_key_values.value_cache[0], cache.kv._expected(58 + rank))
            assert d.receivers[rank].stats()["claimed"] == 1


def _projection(options, stage, rank, *, tp=(2, 2), world=2, cfg=1, sp=1, pp=1, replica=0, **extra):
    def group(width, index=0):
        return SimpleNamespace(world_size=width, rank_in_group=index)

    config = dict(
        stage_id=stage,
        connector_config={"type": mc.NAME, **options},
        omni_from_stage="0",
        omni_to_stage="1",
        need_send_cache=not stage,
        need_recv_cache=bool(stage),
        rank_mapping=dict(from_tp=tp[0], to_tp=tp[1]),
        **extra,
    )
    groups = dict(world=group(world, rank), tp=group(tp[stage], rank), cfg=group(cfg), sp=group(sp), pp=group(pp))
    return config, groups, options, replica


def test_port_projection_single_pass_and_collision_checks(sdk, native):
    options = dict(_settings(), wakeup_scope="fresh")
    base = deepcopy(options)
    for stage in (0, 1):
        for rank in (0, 1):
            resolved = native.KVTransfer.endpoint_config(*_projection(options, stage, rank))
            tx = base["zmq_port"] + 100 + 16 * rank
            rx = base["receiver_zmq_port"] + 16 * rank
            assert resolved["zmq_port"] == [tx, rx][stage]
            assert resolved["sender_zmq_port" if stage else "receiver_zmq_port"] == [rx, tx][stage]
            assert options == base
            with pytest.raises(ValueError):
                native.KVTransfer.endpoint_config(*_projection(options, stage, rank)[:2], resolved, 0)
            for update in (
                {"receiver_zmq_port": base["zmq_port"] + 116},
                {"receiver_zmq_port": 65520},
                {"zmq_port": 65420},
                {"zmq_port": 0},
                {"host": "auto"},
                {"receiver_host": "127.0.0.2"},
                {"protocol": "rdma"},
                {"memory_pool_size": 8192},
                {"receiver_zmq_port": False},
                {"paired_kv_layout": dict(options["paired_kv_layout"], layers=0)},
            ):
                with pytest.raises(ValueError):
                    native.KVTransfer.endpoint_config(*_projection(dict(options, **update), stage, rank))
        for update in (
            {"tp": (2, 1)},
            {"tp": (1, 2)},
            {"world": 1},
            {"pp": 2},
            {"cfg": 2},
            {"sp": 2},
            {"replica": 1},
            {"stage_input_payload_keys": ["sample"]},
            {"stage_output_payload_keys": ["sample"]},
            {"enable_kv_async_prefetch": True},
        ):
            with pytest.raises(ValueError):
                native.KVTransfer.endpoint_config(*_projection(options, stage, 0, **update))
    assert not sdk.engines


@pytest.mark.asyncio
async def test_startup_binds_each_peer_once(sdk, native, tmp_path, monkeypatch):
    with ExitStack() as stack:
        d = _deploy(tmp_path, native, monkeypatch, stack, _settings())
        senders = [m.request_report() for m in d.senders]
        receivers = [m.request_report() for m in d.receivers]
        with pytest.raises(ValueError, match="authorized"):
            d.senders[0].connector.put(0, 1, "blocked", b"no peer")
        for owner, peers in ((d.senders[0], receivers), (d.receivers[0], senders)):
            for variant in ("rank", "contact", "identity", "incarnation"):
                wrong = deepcopy(peers)
                if variant == "rank":
                    wrong.reverse()
                elif variant == "contact":
                    wrong[0]["contact"] = peers[1]["contact"]
                elif variant == "identity":
                    wrong[0]["identity"] = "f" * 64
                else:
                    wrong[0]["contact"]["incarnation"] = "0" * 32
                with pytest.raises((ValueError, RuntimeError, OSError)):
                    owner.authorize_cache_pair(wrong)
        await verify_rust_full_stages(d.orch.stage_pools, local_stages=d.stages)
        for m in (*d.senders, *d.receivers):
            peers = receivers if m in d.senders else senders
            stale = deepcopy(peers)
            for peer in stale:
                peer["contact"]["incarnation"] = "0" * 32
            with pytest.raises((ValueError, RuntimeError, OSError)):
                m.authorize_cache_pair(stale)
            assert m.connector.health()["held_entries"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stages", "field"),
    [((0,), "head_dim"), ((1,), "callback"), ((0, 1), "protocol"), ((0, 1), "slots"), ((1,), "role")],
)
async def test_controller_checks_paired_declaration_before_authorization(
    sdk, native, tmp_path, monkeypatch, stages, field
):
    def forbidden(*args, **kwargs):
        pytest.fail("authorized peers before checking the controller's declaration")

    with ExitStack() as stack:
        d = _deploy(tmp_path, native, monkeypatch, stack, _settings())
        monkeypatch.setattr("vllm_omni.worker.rust_request.authorize_cache_pairs", forbidden)
        for stage in stages:
            config = d.stages[stage].connector_config
            # Only alter the controller. The workers still agree with each other.
            changed = deepcopy(config.omni_kv_config)
            spec = changed["connector_config"]
            if field == "head_dim":
                spec["paired_kv_layout"]["head_dim"] += 1
            elif field == "callback":
                spec["receiver_zmq_port"] -= 1
            elif field == "protocol":
                spec["protocol"] = "rdma"
            elif field == "slots":
                spec["max_pending_transfers"] = 2
            else:
                spec["role"] = "sender"
            config.omni_kv_config = changed
        with pytest.raises((RuntimeError, ValueError), match="paired TP2|Paired cache|protocol=tcp|loopback contacts"):
            await verify_rust_full_stages(d.orch.stage_pools, local_stages=d.stages)
        assert len(sdk.engines) == 4


@pytest.mark.asyncio
async def test_controller_accepts_equal_normalized_contacts(sdk, native, tmp_path, monkeypatch):
    with ExitStack() as stack:
        d = _deploy(tmp_path, native, monkeypatch, stack, dict(_settings(), role="auto"))
        for i, stage in enumerate(d.stages):
            spec = stage.connector_config.omni_kv_config["connector_config"]
            assert spec["role"] == ("receiver" if i else "sender")
            spec.update(max_pending_transfers=1024, control_timeout_ms="500", buffer_ttl_seconds=300.0)
        await verify_rust_full_stages(d.orch.stage_pools, local_stages=d.stages)
        assert len(sdk.engines) == 4


@pytest.mark.asyncio
async def test_target_activation_failure_unwinds_all_four_owners(sdk, native, tmp_path, monkeypatch):
    activated = []
    with ExitStack() as stack:
        d = _deploy(tmp_path, native, monkeypatch, stack, _settings())

        def fail_target(client, stage):
            original = client.collective_rpc_async

            async def rpc(*, method, timeout, args, kwargs):
                if method == "authorize_native_cache_pair" and stage == 1:
                    raise RuntimeError("receiver authorization failed")
                value = await original(method=method, timeout=timeout, args=args, kwargs=kwargs)
                if method == "authorize_native_cache_pair":
                    activated.append(stage)
                return value

            monkeypatch.setattr(client, "collective_rpc_async", rpc)

        for stage, client in enumerate(d.clients):
            fail_target(client, stage)
        with pytest.raises(RuntimeError, match="Incomplete paired cache activation"):
            await verify_rust_full_stages(d.orch.stage_pools, local_stages=d.stages)
        assert activated == [0]
        assert not getattr(d.orch.stage_pools[1], "_native_diffusion_binding", None)
    assert len(sdk.engines) == 4
    assert all(engine.closed == 1 and not engine.registered for engine in sdk.engines.values())


def test_sender_reads_independent_world_group_before_open(sdk, native, tmp_path, monkeypatch):
    world = cache.kv._groups(4)
    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", "rust_full")
    monkeypatch.setattr("vllm.distributed.parallel_state.get_world_group", lambda: world[0])
    with ExitStack() as stack, pytest.raises(ValueError, match="world=TP"):
        cache._deploy(cache.HY, monkeypatch, stack, native, path=_path(tmp_path, _settings()))
    assert not sdk.engines


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["late", "timeout", "digest"])
async def test_unverified_single_rank_never_installs_a_prefix(sdk, native, tmp_path, monkeypatch, fault):
    from vllm_omni.distributed.omni_connectors.kv_transfer_manager import KVPrefetchConsumeError

    options = _settings()
    options["transfer_timeout_ms"] = 150 if fault == "timeout" else 4000
    with ExitStack() as stack:
        d = _deploy(tmp_path, native, monkeypatch, stack, options)
        await verify_rust_full_stages(d.orch.stage_pools, local_stages=d.stages)
        (request,) = await cache._admit(d)
        cache._send(d, request, 3, monkeypatch, include_unused_layer=False)
        sample = await cache._handoff(d, cache.HY)
        requests = [deepcopy(sample) for _ in d.receivers]
        engine = sdk.engines[d.senders[1].connector.get_connection_info()["rpc_port"]]
        if fault == "timeout":
            engine.resume.clear()
        else:
            engine.fault = fault

        def receive(rank, manager):
            with pytest.raises(KVPrefetchConsumeError):
                manager.receive_multi_kv_cache_distributed(requests[rank])

        try:
            cache.kv._parallel(d.receivers, receive)
            assert engine.started.is_set() and engine.calls == 1
            assert not any(getattr(req, "past_key_values", None) for req in requests)
            assert d.receivers[0].connector.health()["guards_verified"] == 1
            if fault == "late":
                for owner in (d.senders[1], d.receivers[1]):
                    status = owner.connector.health()
                    assert status["quarantined"] == status["held_entries"] == 1
                assert engine.delayed
                engine.delayed()
            if fault == "timeout":
                assert engine.registered and d.receivers[1].connector.health()["held_entries"] == 1
        finally:
            engine.resume.set()


def test_hunyuan_tcp_deployment_is_separate_from_rdma(sdk, native, monkeypatch):
    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", "rust_full")
    with pytest.raises(ValueError, match="RDMA provider is not qualified"):
        cache.bridge._pipeline(cache.HY)
    path = Path(__file__).resolve().parents[2] / "rust/examples/hunyuan_image_3_moe_mooncake_tp2.yaml"
    for field, value in {
        "POOL_BYTES": 2 << 20,
        "LAYERS": 1,
        "DTYPE": "float32",
        "HEADS": 4,
        "HEAD_DIM": 2,
        "MAX_TOKENS": 128,
    }.items():
        monkeypatch.setenv("OMNI_MC_TP_" + field, str(value))
    stages, transfer = cache.bridge._pipeline(cache.HY, path=str(path))
    assert [s.parallel_config.tensor_parallel_size for s in stages] == [2, 2]
    assert not stages[1].connector_config.omni_kv_config["enable_kv_async_prefetch"]
    assert transfer.connectors[("0", "1")].extra["paired_kv_layout"] == _settings()["paired_kv_layout"]
    assert not sdk.engines


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["dtype", "shape", "sequence", "layer", "put"])
async def test_single_invalid_rank_reports_cohort_failure(sdk, native, tmp_path, monkeypatch, fault):
    with ExitStack() as stack:
        options = dict(_settings(), max_pending_transfers=1)
        d = _deploy(tmp_path, native, monkeypatch, stack, options)
        await verify_rust_full_stages(d.orch.stage_pools, local_stages=d.stages)
        owner, stream = "invalid", uuid4().hex
        if fault == "put":
            # Fill only the second source. Its definite rejection must unwind
            # the first source's offer without touching this other generation.
            assert d.senders[1].connector.put(0, 1, "busy", b"held")[0]

        def send(rank, tx):
            tx.register_cache_stream(owner, stream)
            tensor = cache.kv._tensor(rank)
            data = {owner: dict(seq_len=5, block_ids=[2, 0], _native_kv_stream=stream)}
            if rank == 1:
                if fault == "dtype":
                    tensor = tensor.bfloat16()
                elif fault == "shape":
                    tensor = tensor[:, :, :2]
                elif fault == "sequence":
                    data[owner]["custom_metadata"] = {"seq_len": 4}
            value: list[tuple[torch.Tensor, torch.Tensor] | None] = [(tensor, tensor)]
            if rank == 1 and fault == "layer":
                value.append(None)
            return tx.send_outcomes(data, value, 4, "auto")

        for sent, failures in cache.kv._parallel(d.senders, send):
            assert not sent and set(failures) == {owner}
        assert d.senders[1].stats()["sent"] == 0
        assert all(r.stats()["claimed"] == 0 for r in d.receivers)
        assert d.senders[0].connector.health()["held_entries"] == 0
        assert d.senders[0].stats()["sent"] == (1 if fault == "put" else 0)
        second = d.senders[1].connector.health()
        assert second["puts"] == (1 if fault == "put" else 0)
        assert second["bytes_transferred"] == (len(b"held") if fault == "put" else 0)
        if fault == "put":
            buffer = d.receivers[1].connector.get(0, 1, "busy")[0]
            assert buffer.to_bytes() == b"held"
            buffer.release()
        for tx in d.senders:
            assert tx.connector.health()["held_entries"] == 0
        (request,) = await cache._admit(d)
        cache._send(d, request, 8, monkeypatch, include_unused_layer=False)
        sample = await cache._handoff(d, cache.HY)
        requests = [deepcopy(sample) for _ in d.receivers]
        cache.kv._distributed(d.receivers, requests)
        for rank, req in enumerate(requests):
            torch.testing.assert_close(req.past_key_values.key_cache[0], cache.kv._expected(8 + rank))


@pytest.mark.asyncio
async def test_rank_vote_preserves_valid_sibling_and_releases_unused_offer(sdk, native, tmp_path, monkeypatch):
    options = dict(_settings(), max_pending_transfers=1)
    with ExitStack() as stack:
        d = _deploy(tmp_path, native, monkeypatch, stack, options)
        await verify_rust_full_stages(d.orch.stage_pools, local_stages=d.stages)
        streams = {owner: uuid4().hex for owner in ("a", "b")}

        def send(rank, tx):
            data = {}
            for owner in reversed(streams) if rank else streams:
                tx.register_cache_stream(owner, streams[owner])
                data[owner] = dict(seq_len=5, block_ids=[2, 0], _native_kv_stream=streams[owner])
            if rank:
                data["a"]["custom_metadata"] = {"seq_len": 4}
            # MRv2 uses a dense list of runner-device cache tensors.
            blocks = cache.kv._tensor(rank)
            return tx.send_outcomes(data, [torch.stack([blocks, blocks + 10])], 4, "auto")

        for sent, failures in cache.kv._parallel(d.senders, send):
            assert sent == ["b"] and set(failures) == {"a"}
        for tx in d.senders:
            assert tx.release_cache_streams([streams["a"]]) == 0
            assert tx.connector.health()["held_entries"] == 1
            assert tx.release_cache_streams([streams["b"]]) == 1
            assert tx.release_cache_streams([streams["b"]]) == 0
            assert tx.connector.health()["held_entries"] == 0

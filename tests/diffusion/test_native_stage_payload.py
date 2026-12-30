# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Synchronous diffusion payloads at the native/legacy worker boundary."""

from __future__ import annotations

import hashlib
import json
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch

from tests.distributed.omni_connectors.test_native_kv_transfer import _groups
from vllm_omni.diffusion.worker.diffusion_model_runner import DiffusionModelRunner
from vllm_omni.distributed.omni_connectors import native_kv
from vllm_omni.distributed.omni_connectors.connectors.base import PermanentTransferError
from vllm_omni.distributed.omni_connectors.kv_transfer_manager import (
    KVPrefetchConsumeError,
    OmniKVTransferManager,
)
from vllm_omni.distributed.omni_connectors.utils.serialization import OmniSerde

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
ENV = "VLLM_OMNI_CONNECTOR_BACKEND"
HANDLE = "_stage_payload_transfer"
KEY = "external_0_0"
MARKER = "_stage_receipt_transfer"


def request(name="r", wire="external", *, receipt=None, **prompt):
    req = SimpleNamespace(request_id=name, external_req_id=wire, prompt=prompt, sampling_params=SimpleNamespace())
    req.stage_payload_receipt = receipt
    if HANDLE in prompt or receipt is not None:
        req._stage_payload_tag = pytest.importorskip("_omni_shm").StageTransfer._bind(name, prompt.get(HANDLE, receipt))
    return req


def output(**payload):
    return SimpleNamespace(custom_output=payload)


def config(
    stage, scope, atomic=False, *, inputs=None, outputs=None, optional=(), parallel=None, connector=None, **options
):
    cfg = dict(
        stage_id=stage,
        omni_from_stage="0",
        omni_to_stage="1",
        connector_config=connector or dict(type="SharedMemoryConnector", wakeup_scope=scope, atomic_chunk_shm=atomic),
    )
    cfg.update(options)
    return SimpleNamespace(
        stage_id=stage,
        omni_kv_config=cfg,
        cfg_kv_collect_func=None,
        kv_transfer_config=None,
        stage_input_payload_keys=inputs if inputs is not None else (() if stage == 0 else ("embedding",)),
        stage_output_payload_keys=outputs if outputs is not None else (() if stage == 1 else ("embedding",)),
        stage_input_optional_payload_keys=optional,
        parallel_config=parallel,
    )


@pytest.fixture
def native(monkeypatch):
    module = pytest.importorskip("_omni_shm")
    assert module.STAGE_TRANSFER_API_VERSION == 1
    monkeypatch.setenv(ENV, "rust_full")
    return module


@pytest.fixture
def stage(native, monkeypatch):
    scope = uuid.uuid4().hex
    with ExitStack() as stack:

        def runner(index, *, legacy=False, groups=None, mesh=None, no_peer=False, **options):
            # A separate producer scope exercises a real pre-link rejection.
            raw = config(index, uuid.uuid4().hex if no_peer else scope, **options)
            model = object.__new__(DiffusionModelRunner)
            model.pipeline = None
            model.od_config = raw
            model.device = torch.device("cpu")
            model._local_rank = 0
            with monkeypatch.context() as mp:
                if legacy:
                    mp.delenv(ENV, raising=False)
                if groups is not None:
                    mp.setattr(native_kv, "_groups", lambda: groups)
                if mesh:
                    from vllm_omni.diffusion.distributed import parallel_state

                    for key, value in mesh.items():
                        mp.setattr(parallel_state, f"get_{key}_group", lambda value=value: value)
                manager = OmniKVTransferManager.from_od_config(raw)
                stack.callback(manager.close)
                model.kv_transfer_manager = manager
                model.init_omni_connectors(raw, manager, synchronous=True)
                if legacy:
                    assert manager.connector is not None
                else:
                    assert isinstance(model._native_stage_transfer, native.StageTransfer)
            return model

        yield runner


def _publication(value, handle, base):
    raw = json.loads(value.stage_payload_receipt)
    assert raw["key"] == base and raw["version"] == 3
    nonce = raw["publication"]
    assert len(nonce) == 32 and int(nonce, 16) >= 0
    assert handle["key"] == f"omni-stage-v2-{hashlib.sha256(base.encode()).hexdigest()}-{nonce}"
    return handle["key"]


def _blocked(*args, **kwargs):
    pytest.fail("native payload invoked a Python connector, codec, policy or poller")


@pytest.mark.parametrize("atomic", [False, True])
@pytest.mark.parametrize("legacy_send,legacy_receive", [(False, False), (True, False), (False, True)])
def test_stage_mixed_shm_roundtrip(stage, legacy_send, legacy_receive, atomic):
    tx = stage(0, legacy=legacy_send, atomic=atomic, outputs=("embedding", "optional", "ignored"))
    rx = stage(
        1, legacy=legacy_receive, atomic=atomic, inputs=("embedding", "optional", "inline"), optional=("optional",)
    )
    tensor = torch.arange(12).reshape(3, 4).float()
    value = output(embedding={"hidden": [tensor]}, ignored=9, optional=None, other="untouched")
    tx._maybe_send_stage_payload([request()], [value])
    handle = value.custom_output.pop(HANDLE)
    if legacy_send:
        assert handle["key"] == KEY
    else:
        _publication(value, handle, KEY)
    assert handle["payload_keys"] == ["embedding", "ignored"]
    assert value.custom_output == dict(optional=None, other="untouched")
    req = request(
        "local",
        receipt=getattr(value, "stage_payload_receipt", None),
        additional_information={"inline": 7},
        **{HANDLE: handle},
    )
    rx._maybe_recv_stage_payload(req)
    assert HANDLE not in req.prompt
    additional = req.prompt["additional_information"]
    assert additional["inline"] == 7 and set(additional) == {"embedding", "inline"}
    torch.testing.assert_close(additional["embedding"]["hidden"][0], tensor)


def test_native_stage_bypasses_python_policy_and_uses_live_device(stage, native, monkeypatch):
    tx, rx = stage(0), stage(1)
    for plane in (tx, rx):
        for name in (
            "_stage_payload_connector",
            "_stage_payload_recv_spec",
            "recv_stage_payload",
            "_broadcast_tp_payload_packet",
        ):
            monkeypatch.setattr(plane, name, _blocked)
    for name in ("serialize", "deserialize", "serialize_into"):
        monkeypatch.setattr(OmniSerde, name, _blocked)
    for name in ("put", "get", "get_with_deadline"):
        monkeypatch.setattr(native.NativeEndpoint, name, _blocked)
    value = output(embedding={"data": [torch.ones(3)]})
    tx._maybe_send_stage_payload([request()], [value])
    rx.pipeline = SimpleNamespace(device=torch.device("meta"))
    req = request(receipt=value.stage_payload_receipt, **value.custom_output)
    rx._maybe_recv_stage_payload(req)
    assert req.prompt["additional_information"]["embedding"]["data"][0].device.type == "meta"
    assert tx._native_stage_transfer.stats()["committed"] == rx._native_stage_transfer.stats()["applied"] == 1


def test_implicit_missing_payload_requires_complete_inline(stage):
    rx = stage(1)
    plane = rx._native_stage_transfer
    req = request(additional_information={"embedding": "fallback"})
    plane.receive(req, retry_seconds=0)
    assert req.prompt["additional_information"] == {"embedding": "fallback"}
    assert plane.stats()["inline"] == 1
    with pytest.raises(PermanentTransferError, match="embedding"):
        plane.receive(request("other", "other"), retry_seconds=0)


def test_rejection_keeps_fields_inline(stage):
    tx, rx = stage(0), stage(1)
    connector = tx.kv_transfer_manager.connector
    assert connector.put(0, 1, KEY, {"old": 1})[0]
    tx = stage(0, no_peer=True)
    value = output(embedding=9)
    tx._maybe_send_stage_payload([request()], [value])
    assert value.custom_output["embedding"] == 9 and MARKER in value.custom_output
    stats = tx._native_stage_transfer.stats()
    assert stats["rejected"] == 1 and stats["rejection_reason"]
    assert rx.kv_transfer_manager.connector.get("0", "1", KEY)[0] == {"old": 1}


@pytest.mark.parametrize(
    "change",
    [
        dict(key="unrelated_0_0"),
        dict(from_stage=3),
        dict(to_stage=4),
        dict(size_bytes=-1),
        dict(size_bytes=2**63),
        dict(payload_keys=[]),
        dict(payload_keys=["embedding", "embedding"]),
        dict(payload_keys=HANDLE),
        dict(metadata=[]),
    ],
)
def test_forged_handle_rejected_before_claim(stage, change):
    tx, rx = stage(0), stage(1)
    value = output(embedding=torch.zeros(2))
    tx._maybe_send_stage_payload([request()], [value])
    handle = dict(value.custom_output[HANDLE])
    req = request(additional_information={"embedding": "backup"}, **{HANDLE: handle})
    handle.update(change)
    with pytest.raises(PermanentTransferError):
        rx._native_stage_transfer.receive(req, retry_seconds=0)
    assert req.prompt[HANDLE] is handle and req.prompt["additional_information"]["embedding"] == "backup"
    assert rx.kv_transfer_manager.connector.get("0", "1", value.custom_output[HANDLE]["key"]) is not None
    assert rx._native_stage_transfer.stats()["claimed"] == 0


@pytest.mark.parametrize("error", ["empty", "nil", "wrong_fields", "wrong_size", "missing"])
def test_claimed_payload_never_downgrades_to_inline(stage, error):
    tx, rx = stage(0), stage(1)
    data = {"empty": {}, "nil": None, "wrong_fields": {"x": 3}, "missing": {"embedding": None}}.get(
        error, {"embedding": 8}
    )
    ok, size, metadata = tx.kv_transfer_manager.connector.put(0, 1, KEY, data)
    assert ok
    handle = dict(
        key=KEY,
        from_stage="0",
        to_stage="1",
        size_bytes=size + int(error == "wrong_size"),
        payload_keys=["embedding"],
        metadata=metadata,
    )
    req = request(additional_information=dict(embedding="inline"), **{HANDLE: handle})
    plane = rx._native_stage_transfer
    with pytest.raises(PermanentTransferError):
        plane.receive(req, retry_seconds=0)
    assert req.prompt[HANDLE] is handle and req.prompt["additional_information"]["embedding"] == "inline"
    assert plane.stats()["applied"] == 0
    with pytest.raises(PermanentTransferError, match="already claimed"):
        plane.receive(req, retry_seconds=0)


def test_unknown_vendor_completion_never_falls_back(stage, monkeypatch):
    from tests.distributed.omni_connectors.test_native_stores import _SDK, MC

    sdk = _SDK()

    def fail(key, data, pin):
        sdk.writes.append(key)
        sdk.data[key] = data
        raise RuntimeError("ack lost")

    monkeypatch.setattr(sdk, "put", fail)
    sdk.install(monkeypatch, MC)
    tx = stage(0, connector={"type": MC})
    req, value = request(), output(embedding=torch.arange(6))
    for _ in range(2):
        with pytest.raises(PermanentTransferError, match="uncertain"):
            tx._maybe_send_stage_payload([req], [value])
        tx.kv_transfer_manager.abort_requests(["r"])
    assert HANDLE not in value.custom_output and "embedding" in value.custom_output
    stats = tx._native_stage_transfer.stats()
    assert len(sdk.writes) == stats["uncertain"] == stats["fenced"] == 1
    assert stats["rejected"] == stats["committed"] == 0


def test_duplicate_and_dummy_requests_do_not_publish(stage):
    tx, rx = stage(0), stage(1)
    values = [output(embedding=3), output(embedding=4)]
    for reqs in ([request()], [request(), request("a")], [request(), request(wire="aaa")]):
        with pytest.raises(PermanentTransferError):
            tx._maybe_send_stage_payload(reqs, values)
    dummy = request("dummy_req_id/0")
    tx._maybe_send_stage_payload([dummy], [values[0]])
    rx._maybe_recv_stage_payload(dummy)
    assert tx.kv_transfer_manager.connector.health()["puts"] == rx.kv_transfer_manager.connector.health()["gets"] == 0
    assert [o.custom_output for o in values] == [{"embedding": 3}, {"embedding": 4}]


def test_no_edge_and_abi_mismatch_are_startup_errors(stage, native, monkeypatch):
    rx = stage(1, omni_from_stage=None)
    with pytest.raises(PermanentTransferError, match="incoming"):
        rx._maybe_recv_stage_payload(request())
    with pytest.raises(ValueError, match="outgoing"):
        stage(0, omni_to_stage=None)
    with pytest.raises(ValueError, match="optional"):
        stage(1, optional=("absent",))
    monkeypatch.delattr(native, "STAGE_TRANSFER_API_VERSION")
    with pytest.raises(RuntimeError, match="version"):
        stage(0)


def test_two_edges_keep_engine_input_source_separate(stage):
    source = stage(0)
    middle = stage(1, outputs=("latents",), engine_input_source=[0], omni_from_stage="1", omni_to_stage="2")
    dest = stage(2, inputs=("latents",), outputs=(), engine_input_source=[1], omni_from_stage="1", omni_to_stage="2")
    emission = output(embedding=9)
    source._maybe_send_stage_payload([request()], [emission])
    req = request(receipt=emission.stage_payload_receipt, **emission.custom_output)
    middle._maybe_recv_stage_payload(req)
    assert req.prompt["additional_information"]["embedding"] == 9
    emission = output(latents=torch.ones(4))
    middle._maybe_send_stage_payload([req], [emission])
    _publication(emission, emission.custom_output[HANDLE], "external_1_0")
    req = request(receipt=emission.stage_payload_receipt, **emission.custom_output)
    dest._maybe_recv_stage_payload(req)
    torch.testing.assert_close(req.prompt["additional_information"]["latents"], torch.ones(4))


def test_implicit_receive_waits_for_publisher_and_preserves_external_key(stage):
    tx, rx = stage(0), stage(1)
    req = request()
    with ThreadPoolExecutor(max_workers=1) as pool:
        work = pool.submit(rx._maybe_recv_stage_payload, req)
        assert tx.kv_transfer_manager.connector.put(0, 1, KEY, dict(embedding=8, extra="ignored"))[0]
        work.result(timeout=4)
    assert req.prompt["additional_information"] == dict(embedding=8)


def _parallel(planes, action, *, failure=False):
    with ThreadPoolExecutor(max_workers=len(planes)) as pool:
        jobs = [pool.submit(action, i, p) for i, p in enumerate(planes)]
        for job in jobs:
            if failure:
                with pytest.raises(PermanentTransferError):
                    job.result(timeout=6)
            else:
                job.result(timeout=6)


def _grid(stage, idx, *, hsdp=False, world=None, atomic=False):
    grid = []
    for rank, handle in enumerate(world or _groups(4)):
        handle.ranks = list(range(4))
        handle.rank = rank
        start = (rank // 2) * 2
        inner = SimpleNamespace(world_size=2, rank_in_group=rank % 2, rank=rank, ranks=[start, start + 1])
        outer = SimpleNamespace(world_size=2, rank_in_group=rank // 2, rank=rank, ranks=[rank % 2, rank % 2 + 2])
        if hsdp:
            groups = {"world": handle}
            mesh = {"fs": inner, "hsdp_replicate": outer}
            parallel = SimpleNamespace(use_hsdp=True, hsdp_shard_size=2, hsdp_replicate_size=2)
        else:
            groups = {"world": handle, "tp": inner, "sp": outer}
            mesh = {}
            parallel = SimpleNamespace(tensor_parallel_size=2, sequence_parallel_size=2)
        grid.append(stage(idx, groups=groups, mesh=mesh, parallel=parallel, atomic=atomic))
    return grid


@pytest.mark.parametrize("hsdp", [False, True])
def test_single_leader_for_complete_stage_grid(stage, hsdp):
    senders, receivers = _grid(stage, 0, hsdp=hsdp), _grid(stage, 1, hsdp=hsdp)
    for grid in (senders, receivers):
        assert [s.is_data_transfer_rank() for s in grid] == [True, False, False, False]
    tensor = torch.arange(4).reshape(2, 2).float()
    values = [output(embedding={"data": [tensor]}, local=0), *(output(local=rank) for rank in (1, 2, 3))]
    _parallel(senders, lambda i, tx: tx._maybe_send_stage_payload([request()], [values[i]]))
    handle = values[0].custom_output[HANDLE]
    for i, value in enumerate(values):
        assert value.custom_output == {"local": i, HANDLE: handle}
    reqs = [request(receipt=values[0].stage_payload_receipt, **{HANDLE: handle}) for _ in receivers]
    _parallel(receivers, lambda i, rx: rx._maybe_recv_stage_payload(reqs[i]))
    for req in reqs:
        assert HANDLE not in req.prompt
        torch.testing.assert_close(req.prompt["additional_information"]["embedding"]["data"][0], tensor)
    assert senders[0].kv_transfer_manager.connector.health()["puts"] == 1
    for grid in (senders, receivers):
        assert all(p.kv_transfer_manager.connector is None for p in grid[1:])
    assert [rx._native_stage_transfer.stats()["claimed"] for rx in receivers] == [1, 0, 0, 0]
    assert [rx._native_stage_transfer.stats()["applied"] for rx in receivers] == [1] * 4


@pytest.mark.parametrize("bad", ["cfg", "pp", "dp", "inconsistent_sizes", "missing_sp", "wrong_world", "wrong_rank"])
def test_unsupported_payload_layout_fails_before_use(stage, bad):
    parallel = SimpleNamespace()
    groups = {}
    mesh = {}
    pair = SimpleNamespace(world_size=2, rank_in_group=0)
    if bad == "cfg":
        groups["cfg"] = pair
    elif bad in ("pp", "dp"):
        mesh[bad] = pair
    elif bad == "inconsistent_sizes":
        parallel.use_hsdp = True
        parallel.hsdp_shard_size = 2
    elif bad == "missing_sp":
        parallel.sequence_parallel_size = 2
    elif bad == "wrong_world":
        groups["tp"] = pair
        parallel.tensor_parallel_size = 2
    else:
        groups["world"] = pair
        groups["tp"] = SimpleNamespace(world_size=2, rank_in_group=1)
        parallel.tensor_parallel_size = 2
    with pytest.raises(ValueError, match="payload|group"):
        stage(1, groups=groups, mesh=mesh, parallel=parallel)


@pytest.mark.parametrize("bad", ["admission", "post_claim", "close"])
def test_one_rank_receive_failure_reaches_entire_grid(stage, bad):
    tx = stage(0)
    receivers = _grid(stage, 1)
    value = output(embedding=torch.ones(3))
    tx._maybe_send_stage_payload([request()], [value])
    handle = value.custom_output[HANDLE]
    requests = [request(receipt=value.stage_payload_receipt, **{HANDLE: dict(handle)}) for _ in receivers]
    if bad == "admission":
        requests[2].prompt[HANDLE]["size_bytes"] += 1
    if bad == "post_claim":
        receivers[2].device = "not-a-device"
    if bad == "close":
        receivers[2].kv_transfer_manager.close()
    _parallel(receivers, lambda i, rx: rx._maybe_recv_stage_payload(requests[i]), failure=True)
    assert all(HANDLE in req.prompt and "additional_information" not in req.prompt for req in requests)
    assert all(not p._native_stage_transfer.stats()["active"] for p in receivers)
    assert receivers[0]._native_stage_transfer.stats()["claimed"] == int(bad == "post_claim")
    assert (receivers[0].kv_transfer_manager.connector.get(0, 1, handle["key"]) is None) == (bad == "post_claim")


@pytest.mark.parametrize("post_put", [False, True])
def test_failed_sender_vote_does_not_strip_fields(stage, post_put):
    world = _groups(4)
    original = world[2].broadcast_object
    touched = []

    def corrupt(value, src):
        msg = original(value, src)
        if isinstance(msg, dict) and "handles" in msg:
            touched.append(msg["handles"]["r"]["key"])
            return {**msg, "rejected": 9}
        return msg

    if post_put:
        world[2].broadcast_object = corrupt
    senders = _grid(stage, 0, world=world)
    rx = stage(1)
    values = [output(embedding=i) for i in range(4)]
    reqs = [request() for _ in range(4)]
    if not post_put:
        reqs[3].external_req_id = "wrong"
    _parallel(senders, lambda i, tx: tx._maybe_send_stage_payload([reqs[i]], [values[i]]), failure=True)
    assert [v.custom_output for v in values] == [dict(embedding=i) for i in range(4)]
    assert senders[0].kv_transfer_manager.connector.health()["puts"] == int(post_put)
    if post_put:
        [key] = touched
        assert rx.kv_transfer_manager.connector.get(0, 1, key) is None


@pytest.mark.parametrize("aborted", [False, True])
def test_close_while_follower_waits_for_tensor_does_not_commit(stage, aborted):
    tx = stage(0)
    world = _groups(4)
    receivers = _grid(stage, 1, world=world)
    entered, resume = threading.Event(), threading.Event()
    broadcast = world[2].broadcast_tensor_dict

    def pause(data, src):
        result = broadcast(data, src)
        entered.set()
        assert resume.wait(3)
        return result

    world[2].broadcast_tensor_dict = pause
    value = output(embedding=torch.ones(3))
    tx._maybe_send_stage_payload([request()], [value])
    requests = [request(receipt=value.stage_payload_receipt, **value.custom_output) for _ in receivers]
    with ThreadPoolExecutor(max_workers=1) as pool:
        running = pool.submit(
            _parallel, receivers, lambda i, rx: rx._maybe_recv_stage_payload(requests[i]), failure=True
        )
        try:
            assert entered.wait(2)
            manager = receivers[2].kv_transfer_manager
            assert receivers[2]._native_stage_transfer.stats()["active"] == 1
            if aborted:
                manager.abort_requests(["r"])
            else:
                manager.close()
        finally:
            resume.set()
        running.result(timeout=6)
    assert all(HANDLE in req.prompt and "additional_information" not in req.prompt for req in requests)
    assert all(p._native_stage_transfer.stats()["active"] == 0 for p in receivers)


@pytest.mark.parametrize("accepted", [False, True])
def test_actual_wan_handoff_preserves_inline_on_rejected_put(stage, accepted):
    from vllm_omni.model_executor.models.wan2_2.pipeline import WAN2_2_EG_PIPELINE
    from vllm_omni.model_executor.stage_input_processors.diffusion_disagg import diffusion_stage_handoff

    producer, consumer = WAN2_2_EG_PIPELINE.stages
    tx = stage(0, outputs=producer.stage_output_payload_keys)
    rx = stage(1, inputs=consumer.stage_input_payload_keys, optional=consumer.stage_input_optional_payload_keys)
    tensor = torch.arange(8)
    if not accepted:
        assert tx.kv_transfer_manager.connector.put(0, 1, KEY, dict(prompt_embeds="stale"))[0]
        tx = stage(0, outputs=producer.stage_output_payload_keys, no_peer=True)
    result = output(prompt_embeds=tensor, negative_prompt_embeds=None, wan_conditioning_metadata={"has_image": False})
    tx._maybe_send_stage_payload([request()], [result])
    [prompt] = diffusion_stage_handoff(
        [result],
        {
            "prompt": "snow",
            "prompt_embeds": "stale",
            "negative_prompt_embeds": "stale",
            "additional_information": {"prompt_embeds": "stale", "negative_prompt_embeds": "stale"},
        },
    )
    assert (HANDLE in prompt) == accepted
    req = request(receipt=result.stage_payload_receipt, **prompt)
    rx._maybe_recv_stage_payload(req)
    additional = req.prompt["additional_information"]
    torch.testing.assert_close(additional["prompt_embeds"], tensor)
    assert additional["wan_conditioning_metadata"] == {"has_image": False}
    assert MARKER not in req.prompt and req.stage_payload_receipt is None
    assert "negative_prompt_embeds" not in additional
    assert rx._native_stage_transfer.stats()["claimed"] == int(accepted)
    if not accepted:
        assert rx.kv_transfer_manager.connector.get("0", "1", KEY)[0] == dict(prompt_embeds="stale")


def test_actual_minimax_h3_implicit_and_inline_forms(stage):
    from vllm_omni.model_executor.models.minimax_h3.pipeline import MINIMAX_H3_PIPELINE

    keys = MINIMAX_H3_PIPELINE.stages[1].stage_input_payload_keys
    tx, rx = stage(0), stage(1, inputs=keys)
    tensor = torch.arange(7)
    data = {"encoder_output": {"states": tensor}}
    assert tx.kv_transfer_manager.connector.put(0, 1, KEY, data)[0]
    req = request()
    rx._maybe_recv_stage_payload(req)
    torch.testing.assert_close(req.prompt["additional_information"]["encoder_output"]["states"], tensor)
    req = request("inline", "inline", additional_information=data.copy())
    rx._maybe_recv_stage_payload(req)
    assert rx._native_stage_transfer.stats()["inline"] == rx._native_stage_transfer.stats()["claimed"] == 1


@pytest.mark.parametrize("malformed", [None, "kv", "payload"])
@pytest.mark.parametrize("prefetch", [False, True])
def test_shared_session_preserves_independent_payload_and_kv_receipts(stage, native, malformed, prefetch):
    mapping = {"from_tp": 1, "to_tp": 1}
    tx = stage(0, need_send_cache=True, rank_mapping=mapping)
    rx = stage(1, need_recv_cache=True, rank_mapping=mapping, enable_kv_async_prefetch=prefetch)
    mgr = rx.kv_transfer_manager
    assert rx._kv_transfer_manager is mgr
    tensor = torch.arange(16).float().reshape(2, 2, 2, 2)
    value = output(embedding=tensor)
    tx._maybe_send_stage_payload([request()], [value])
    if malformed == "payload":
        value.custom_output[HANDLE]["payload_keys"] = ["wrong"]
    connector = tx.kv_transfer_manager.connector
    if malformed == "kv":
        key = native.KVPlan(1, 1, 0).send_keys("r", "0", "1")[0]
        assert connector.put(0, 1, key, b"bad")[0]
    else:
        assert tx.kv_transfer_manager.send_outcomes(
            {"r": dict(seq_len=2, block_ids=[1])}, [(tensor, tensor + 10)], 2, "auto"
        ) == (["r"], {})
    rx._initialize_generator = Mock()
    rx._kv_prefetch_enabled = prefetch
    if prefetch:
        mgr.start_prefetch(dict(request_id="r"))
    req = request(receipt=value.stage_payload_receipt, **value.custom_output)

    def prepare():
        rx._prepare_request_for_forward(req, od_config=rx.od_config, use_prefetch=prefetch)

    if malformed:
        with pytest.raises(KVPrefetchConsumeError if malformed == "kv" else PermanentTransferError):
            prepare()
        rx._initialize_generator.assert_not_called()
        assert getattr(req, "past_key_values", None) is None
        if malformed == "payload":
            assert HANDLE in req.prompt
            if not prefetch:
                assert mgr.stats()["claimed"] == 0
    else:
        prepare()
        rx._initialize_generator.assert_called_once_with(req.sampling_params)
        torch.testing.assert_close(req.past_key_values.key_cache[0], tensor[1])
    if malformed != "payload":
        torch.testing.assert_close(req.prompt["additional_information"]["embedding"], tensor)
        assert mgr.stats()["claimed"] == 1


def test_external_diffusion_kv_service_keeps_payload_owner(native, monkeypatch):
    from vllm_omni.diffusion.worker import diffusion_model_runner as runner_module

    scope = uuid.uuid4().hex
    tx = OmniKVTransferManager.from_od_config(config(0, scope))
    raw = config(1, scope)
    raw.kv_transfer_config = object()
    raw.diffusion_attention_schedule = None
    monkeypatch.setattr(runner_module, "DiffusionKVModelRunnerBackend", Mock())
    runner = DiffusionModelRunner(SimpleNamespace(), raw, torch.device("cpu"))
    owner = runner._kv_transfer_manager
    try:
        assert runner.kv_transfer_manager is None and isinstance(owner, native.KVTransfer)
        assert not hasattr(runner, "_recv_thread")
        runner._initialize_generator = Mock()
        assert tx.connector.put(0, 1, KEY, dict(embedding=31))[0]
        req = request()
        runner._prepare_request_for_forward(req, od_config=raw)
        assert req.prompt["additional_information"] == dict(embedding=31)
        runner._initialize_generator.assert_called_once_with(req.sampling_params)
        bad = request("bad", "bad")
        with pytest.raises(PermanentTransferError):
            runner._native_stage_transfer.receive(bad, retry_seconds=0)
        assert runner._native_stage_transfer.stats()["failed"] == 1
        runner.release_step_requests(["bad"])
        assert runner._native_stage_transfer.stats()["failed"] == 0
    finally:
        tx.close()
        owner.close()
    with pytest.raises(PermanentTransferError, match="closed"):
        runner._maybe_recv_stage_payload(request())


@pytest.mark.parametrize("use_native", [True, False])
def test_h3_omitted_conditioning_never_attests_old_prompt_as_receipt(stage, monkeypatch, use_native):
    from vllm_omni.model_executor.stage_input_processors.minimax_h3 import encoder2diffusion
    from vllm_omni.worker.rust_full import resolve_input_processor

    tx = stage(0)
    rx = stage(1, inputs=("encoder_output",))
    original: dict[str, Any] = {
        "encoder_output": "old-top",
        "additional_information": {"encoder_output": "old", "global_request_id": "external"},
    }
    completion = SimpleNamespace(multimodal_output=None)
    source = SimpleNamespace(request_id="external", finished=True, outputs=[completion])
    if not use_native:
        monkeypatch.delenv(ENV)
    processor = (
        resolve_input_processor(encoder2diffusion.__module__ + ".encoder2diffusion")
        if use_native
        else encoder2diffusion
    )
    transformed = processor([source], original)
    assert isinstance(transformed, dict)
    assert original["additional_information"]["encoder_output"] == "old"
    if not use_native:
        assert transformed["additional_information"]["encoder_output"] == "old"
        assert transformed["encoder_output"] == "old-top"
        return
    assert "encoder_output" not in transformed and "encoder_output" not in transformed["additional_information"]
    assert tx.kv_transfer_manager.connector.put(0, 1, KEY, dict(encoder_output="fresh"))[0]
    req = request(**transformed)
    rx._maybe_recv_stage_payload(req)
    assert req.prompt["additional_information"]["encoder_output"] == "fresh"


@pytest.mark.parametrize("route", ["inline", "implicit", "explicit"])
def test_duplicate_priority_commits_both_prompt_views(stage, route):
    tx = stage(0)
    rx = stage(1, inputs=("embedding", "required"))
    req = request(embedding="top", additional_information={"embedding": "additional"})
    if route == "implicit":
        assert tx.kv_transfer_manager.connector.put(0, 1, KEY, dict(embedding="wire", required=0))[0]
    else:
        req.prompt["required"] = 0
        if route == "explicit":
            val = output(embedding="wire")
            tx._maybe_send_stage_payload([request()], [val])
            req = request(receipt=val.stage_payload_receipt, **req.prompt, **val.custom_output)
    rx._maybe_recv_stage_payload(req)
    expected = "additional" if route == "inline" else "wire"
    assert req.prompt["additional_information"] == dict(embedding=expected, required=0)
    assert req.prompt["embedding"] == expected
    assert rx._native_stage_transfer.stats()["claimed"] == int(route != "inline")


@pytest.mark.parametrize("optional_only", [False, True])
def test_inline_does_not_omit_generic_wire_only_optionals(stage, optional_only):
    tx = stage(0)
    rx = stage(1, inputs=("foo", "bar"), optional=("foo", "bar") if optional_only else ("bar",))
    req = request(foo=0)
    assert tx.kv_transfer_manager.connector.put(0, 1, KEY, dict(bar="remote"))[0]
    rx._maybe_recv_stage_payload(req)
    assert req.prompt["additional_information"] == {"foo": 0, "bar": "remote"}


def test_sampling_option_is_not_an_inline_receipt(stage):
    rx = stage(1, inputs=("height",))
    req = request(height=512)
    with pytest.raises(PermanentTransferError, match="height"):
        rx._native_stage_transfer.receive(req, retry_seconds=0)
    assert req.prompt == {"height": 512}


def test_grid_cannot_mix_inline_skip_and_wire_receive(stage):
    tx = stage(0)
    rx = _grid(stage, 1)
    reqs = [request() for _ in rx]
    reqs[3].prompt["embedding"] = 1
    assert tx.kv_transfer_manager.connector.put(0, 1, KEY, dict(embedding=2))[0]
    _parallel(rx, lambda i, r: r._maybe_recv_stage_payload(reqs[i]), failure=True)
    assert rx[0]._native_stage_transfer.stats()["claimed"] == 0
    assert rx[0].kv_transfer_manager.connector.get(0, 1, KEY)[0] == dict(embedding=2)


@pytest.mark.parametrize("bad", [("row", [0, 2]), ("column", [0, 1]), ("repeat", [0, 0])])
def test_exact_mesh_rank_membership_required(stage, bad):
    world = _groups(4)[0]
    world.rank = 0
    world.ranks = [0, 1, 2, 3]
    which, ranks = bad
    tp = SimpleNamespace(rank=0, rank_in_group=0, world_size=2, ranks=ranks if which != "column" else [0, 1])
    sp = SimpleNamespace(rank=0, rank_in_group=0, world_size=2, ranks=ranks if which == "column" else [0, 2])
    with pytest.raises(ValueError, match="rank"):
        stage(1, groups=dict(world=world, tp=tp, sp=sp))


def test_partial_handle_needs_a_default_source(stage):
    model = stage(1, inputs=(), omni_from_stage=None)
    with pytest.raises(PermanentTransferError, match="incoming"):
        model._maybe_recv_stage_payload(request(**{HANDLE: {"key": "partial"}}))


def test_payload_only_followers_never_open_a_provider_or_collective_on_warmup(stage, monkeypatch):
    from vllm_omni.distributed.omni_connectors.factory import OmniConnectorFactory

    monkeypatch.setattr(OmniConnectorFactory, "create_connector", _blocked)
    world = _groups(2)[1]
    world.ranks = [0, 1]
    world.rank = 1
    world.send_object = _blocked
    world.broadcast_object = _blocked
    world.broadcast_tensor_dict = _blocked
    groups = dict(world=world, sp=world)
    tx, rx = stage(0, groups=groups), stage(1, groups=groups)
    req = request("dummy_req_id/1")
    tx._maybe_send_stage_payload([req], [output(embedding=7)])
    rx._maybe_recv_stage_payload(req)
    assert tx.kv_transfer_manager.connector is rx.kv_transfer_manager.connector is None


def test_shared_output_dict_cannot_overwrite_siblings_receipt(stage):
    tx = stage(0)
    value = output(embedding=11)
    with pytest.raises(PermanentTransferError, match="duplicate diffusion output"):
        tx._maybe_send_stage_payload([request(), request("next", "next")], [value, value])
    assert tx.kv_transfer_manager.connector.health()["puts"] == 0
    assert value.custom_output == dict(embedding=11)


def test_mixed_hsdp_and_tp_grid_is_rejected_before_io(stage):
    world = _groups(2)[0]
    world.rank = 0
    world.ranks = [0, 1]
    with pytest.raises(ValueError, match="mixed HSDP"):
        stage(1, groups={"world": world, "tp": world}, mesh={"fs": world})


@pytest.mark.parametrize("partial", [False, True])
def test_full_world_sp_may_overlay_hsdp(stage, partial):
    grid = []
    for i, world in enumerate(_groups(4)):
        world.ranks = list(range(4))
        world.rank = i
        sp = SimpleNamespace(world_size=2, rank=i, rank_in_group=i % 2, ranks=[0, 1]) if partial else world
        if partial:
            with pytest.raises(ValueError, match="full-world SP"):
                stage(1, groups=dict(world=world, sp=sp), mesh={"fs": world})
            return
        grid.append(stage(1, groups=dict(world=world, sp=sp), mesh={"fs": world}))
    tx = stage(0)
    assert tx.kv_transfer_manager.connector.put(0, 1, KEY, dict(embedding=11))[0]
    requests = [request() for _ in grid]
    _parallel(grid, lambda i, rx: rx._maybe_recv_stage_payload(requests[i]))
    assert [r.prompt["additional_information"]["embedding"] for r in requests] == [11] * 4
    assert [p._native_stage_transfer.stats()["claimed"] for p in grid] == [1, 0, 0, 0]


@pytest.mark.parametrize("source", [3, "3"])
@pytest.mark.parametrize("peer", ["payload_sender_info", "kv_sender_info"])
def test_trusted_legacy_custom_key_without_size_or_manifest(stage, source, peer):
    tx, rx = stage(0), stage(1, inputs=(), omni_from_stage=None)
    handle = {"key": "custom-key", "from_stage": "3", "to_stage": "4", "metadata": {"schema_version": 1}}
    req = request(**{HANDLE: handle})
    setattr(req, peer, {"0": {"host": "wrong", "zmq_port": 50000}, source: {"host": "right", "zmq_port": 50003}})
    assert tx.kv_transfer_manager.connector.put(0, 1, "custom-key", {"text_encoder_output": torch.ones(2)})[0]
    rx._maybe_recv_stage_payload(req)
    assert HANDLE not in req.prompt and req._stage_payload_tag is None
    torch.testing.assert_close(req.prompt["additional_information"]["text_encoder_output"], torch.ones(2))


@pytest.mark.parametrize("source", [2, "2"])
@pytest.mark.parametrize("metadata", [None, {"source_host": "right", "source_port": 50002}])
def test_partial_override_resolves_actual_sender_stage(stage, source, metadata):
    tx, rx = stage(0), stage(1)
    req = request(**{HANDLE: {"key": "explicit", "from_stage": "2", "metadata": metadata}})
    req.payload_sender_info = {"0": {"host": "wrong", "zmq_port": 50000}, source: {"host": "right", "zmq_port": 50002}}
    req.kv_sender_info = {"host": "also-wrong", "zmq_port": 50001}
    assert tx.kv_transfer_manager.connector.put(0, 1, "explicit", dict(embedding="correct"))[0]
    rx._maybe_recv_stage_payload(req)
    assert req.prompt == dict(additional_information={"embedding": "correct"})


@pytest.mark.parametrize("bad", ["", "a/receipt", "a..key", "a\\key", "x\0y", "x" * 256])
def test_private_handle_rejects_unsafe_opaque_key_before_io(stage, bad):
    rx = stage(1)
    with pytest.raises(PermanentTransferError, match="invalid diffusion"):
        rx._native_stage_transfer.receive(request(**{HANDLE: dict(key=bad)}), retry_seconds=0)


@pytest.mark.parametrize(
    "bad",
    [
        dict(size_bytes=0),
        dict(size_bytes=2**63),
        dict(size_bytes=True),
        dict(payload_keys=[]),
        dict(payload_keys=["a", "a"]),
        dict(metadata=[]),
        dict(generation="a" * 32),
        dict(metadata={"source_host": "foreign", "source_port": 50001}),
        dict(metadata={"sender_host": "foreign", "sender_zmq_port": 50001}),
        dict(metadata={"shm": {"name": "foreign", "size": 1}}),
    ],
)
def test_invalid_or_foreign_handle_preserves_pending_claim(stage, bad):
    tx, rx = stage(0), stage(1)
    assert tx.kv_transfer_manager.connector.put(0, 1, KEY, dict(embedding=8))[0]
    req = request(**{HANDLE: {"key": KEY, **bad}})
    req.payload_sender_info = {"host": "expected", "zmq_port": 50001}
    with pytest.raises(PermanentTransferError):
        rx._native_stage_transfer.receive(req, retry_seconds=0)
    assert HANDLE in req.prompt
    assert rx.kv_transfer_manager.connector.get(0, 1, KEY)[0] == dict(embedding=8)


@pytest.mark.parametrize("complete", [True, False])
def test_clean_explicit_miss_uses_inline_only_without_an_alternate_lookup(stage, complete):
    tx, rx = stage(0), stage(1)
    assert tx.kv_transfer_manager.connector.put(0, 1, KEY, dict(embedding=123))[0]
    extras = {"embedding": 0} if complete else {}
    req = request(additional_information=extras, **{HANDLE: dict(key="absent")})
    if complete:
        rx._native_stage_transfer.receive(req, retry_seconds=0)
        assert HANDLE not in req.prompt and req.prompt["additional_information"] == {"embedding": 0}
    else:
        with pytest.raises(PermanentTransferError, match="embedding"):
            rx._native_stage_transfer.receive(req, retry_seconds=0)
        assert HANDLE in req.prompt
    assert rx.kv_transfer_manager.connector.get(0, 1, KEY)[0] == dict(embedding=123)


def _stage_message(prompt, inline, streaming, *, name="r", target=1, **kwargs):
    import asyncio
    import multiprocessing

    from vllm_omni.diffusion.inline_stage_diffusion_client import InlineStageDiffusionClient
    from vllm_omni.diffusion.stage_diffusion_client import StageDiffusionClient
    from vllm_omni.diffusion.stage_diffusion_proc import StageDiffusionProc
    from vllm_omni.distributed.omni_connectors.utils.serialization import OmniMsgpackDecoder, OmniMsgpackEncoder
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams
    from vllm_omni.outputs import OmniRequestOutput

    seen = []

    class Engine:
        async def step_streaming(self, request):
            seen.append(request)
            yield [OmniRequestOutput.from_diffusion(request_id=request.request_id, images=[])]

    async def run():
        params = OmniDiffusionSamplingParams()
        if inline:
            local = object.__new__(InlineStageDiffusionClient)
            local._engine = Engine()
            local.od_config = SimpleNamespace(streaming_output=streaming)
            local._started_tasks = set()
            local._tasks = {}
            local._output_queue = asyncio.Queue()
            await local._dispatch_request(name, prompt, params, **kwargs)
        else:
            client = object.__new__(StageDiffusionClient)
            client._engine_dead = False
            client.stage_id = target
            client.replica_id = 0
            client._encoder = OmniMsgpackEncoder()
            client._request_socket = Mock()
            await client.add_request_async(name, prompt, params, **kwargs)
            data = client._request_socket.send.call_args.args[0]
            msg = OmniMsgpackDecoder().decode(data)
            assert "_stage_payload_tag" not in msg
            proc = object.__new__(StageDiffusionProc)
            proc._engine = Engine()
            args = (msg["request_id"], msg["prompt"], msg["sampling_params"])
            assert msg.get("stage_payload_receipt") == kwargs.get("stage_payload_receipt")
            assert msg.get("return_stage_payload", False) == kwargs.get("return_stage_payload", False)
            assert msg.get("payload_sender_info") == kwargs.get("payload_sender_info")
            relay = {
                "stage_payload_receipt": msg.get("stage_payload_receipt"),
                "return_stage_payload": msg.get("return_stage_payload", False),
                "payload_sender_info": msg.get("payload_sender_info"),
            }
            if streaming:
                assert [value async for value in proc._process_streaming_request(*args, **relay)]
            else:
                assert await proc._process_request(*args, **relay)

    asyncio.run(run())
    assert len(seen) == 1
    queue = multiprocessing.get_context("spawn").Queue()
    try:
        queue.put(seen[0])
        restored = queue.get(timeout=3)
    finally:
        queue.close()
        queue.join_thread()
    return restored


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("inline", [False, True])
@pytest.mark.parametrize("use_native", [False, True])
def test_internal_stage_messages_bind_only_native_descriptors(
    stage, native, monkeypatch, streaming, inline, use_native
):
    tx, rx = stage(0), stage(1, legacy=not use_native)
    assert tx.kv_transfer_manager.connector.put(0, 1, "custom-key", {"embedding": 29})[0]
    prompt = {HANDLE: dict(key="custom-key", from_stage="3", to_stage="4", metadata=dict(schema_version=1))}
    if not use_native:
        monkeypatch.delenv(ENV)
    restored = _stage_message(prompt, inline, streaming)
    expected = native.StageTransfer._bind("r", prompt[HANDLE]) if use_native else None
    assert restored._stage_payload_tag == expected
    rx._maybe_recv_stage_payload(restored)
    assert restored.prompt == dict(additional_information=dict(embedding=29))


@pytest.mark.parametrize("entry", [0, 1])
@pytest.mark.parametrize("batch", [False, True])
def test_engine_rejects_user_supplied_handles_before_request_dispatch(native, monkeypatch, batch, entry):
    from vllm_omni.engine.async_omni_engine import AsyncOmniEngine
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    engine = object.__new__(AsyncOmniEngine)
    engine.stage_metadata = [SimpleNamespace(stage_type="diffusion")] * 2
    args = dict(sampling_params_list=[OmniDiffusionSamplingParams()], entry_stage_id=entry)
    raw = {"prompt": "hello", HANDLE: dict(key="custom")}
    prompt = [{"prompt": "ok"}, raw] if batch else raw
    for kind in ("add_request", "streaming_update"):
        with pytest.raises(ValueError, match="reserved"):
            engine._build_add_request_message("r", prompt, message_type=kind, **args)

    class Slotted:
        __slots__ = ("_stage_receipt_transfer",)
        _stage_receipt_transfer: str

    forged = Slotted()
    forged._stage_receipt_transfer = "bad"
    with pytest.raises(ValueError, match="reserved"):
        engine._build_add_request_message("r", forged, **args)
    with pytest.raises(ValueError, match="reserved"):
        engine._build_add_request_message("r", SimpleNamespace(_latents_transfer="bad"), **args)
    ordinary = engine._build_add_request_message("r", {"prompt": "hello"}, **args)
    assert ordinary.prompt["prompt"] == "hello"
    monkeypatch.delenv(ENV)
    old = engine._build_add_request_message("r", raw, **args)
    assert old.prompt[HANDLE] == dict(key="custom")


def test_direct_untrusted_prompt_or_rebound_request_cannot_claim(stage, native):
    from vllm_omni.diffusion.request import OmniDiffusionRequest
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    tx, rx = stage(0), stage(1)
    assert tx.kv_transfer_manager.connector.put(0, 1, "custom", {"embedding": 29})[0]
    handle = {"key": "custom"}
    req = OmniDiffusionRequest(
        request_id="r",
        prompt={HANDLE: handle, "_stage_payload_tag": native.StageTransfer._bind("r", handle)},
        sampling_params=OmniDiffusionSamplingParams(),
    )
    with pytest.raises(PermanentTransferError, match="untrusted"):
        rx._maybe_recv_stage_payload(req)
    rebound = request(**{HANDLE: handle})
    rebound.request_id = "new"
    with pytest.raises(PermanentTransferError, match="untrusted"):
        rx._maybe_recv_stage_payload(rebound)
    assert rx.kv_transfer_manager.connector.get(0, 1, "custom")[0] == {"embedding": 29}


@pytest.mark.parametrize("atomic", [False, True])
def test_definite_rejection_never_claims_unrelated_optional_fields(stage, atomic):
    tx = stage(0, atomic=atomic, outputs=("embedding", "optional"))
    rx = stage(1, atomic=atomic, inputs=("embedding", "optional"), optional=("optional",))
    stale = {"embedding": "OLD", "optional": "stale"}
    assert tx.kv_transfer_manager.connector.put(0, 1, KEY, stale)[0]
    tx = stage(0, atomic=atomic, outputs=("embedding", "optional"), no_peer=True)
    value = output(embedding="NEW")
    tx._maybe_send_stage_payload([request()], [value])
    with pytest.raises(PermanentTransferError, match="receipt"):
        rx._maybe_recv_stage_payload(request(**value.custom_output))
    req = request(receipt=value.stage_payload_receipt, **value.custom_output)
    rx._maybe_recv_stage_payload(req)
    assert req.prompt == {"embedding": "NEW", "additional_information": {"embedding": "NEW"}}
    assert rx._native_stage_transfer.stats()["claimed"] == 0
    assert rx.kv_transfer_manager.connector.get(0, 1, KEY)[0] == stale


@pytest.mark.parametrize("sent", [False, True])
@pytest.mark.parametrize("bad", ["tag", "receipt", "prompt", "marker", "change", "owner"])
def test_native_receipt_loss_is_never_a_miss(stage, sent, bad):
    tx, rx = stage(0), stage(1)
    if not sent:
        tx = stage(0, no_peer=True)
    value = output(embedding="fresh")
    tx._maybe_send_stage_payload([request()], [value])
    req = request(receipt=value.stage_payload_receipt, **value.custom_output)
    if bad == "tag":
        req._stage_payload_tag = None
    elif bad == "receipt":
        req.stage_payload_receipt = None
    elif bad == "marker":
        (req.prompt[HANDLE] if sent else req.prompt).pop(MARKER)
    elif bad == "change":
        req.stage_payload_receipt += b"?"
    elif bad == "owner":
        req.external_req_id = "other"
    else:
        req.prompt = "changed"
    with pytest.raises(PermanentTransferError):
        rx._native_stage_transfer.receive(req, retry_seconds=0)
    assert rx._native_stage_transfer.stats()["claimed"] == 0


@pytest.mark.parametrize("direction", ["send", "receive"])
def test_abort_after_irrevocable_local_vote_cannot_split_the_grid(stage, direction):
    world = _groups(4)
    idx = int(direction == "receive")
    grid = _grid(stage, idx, world=world)
    peer = stage(1 - idx)
    original = world[2].send_object
    votes = []

    def send_vote(status, dst):
        if status[0] in {"stage send receipts", "stage receive receipt"}:
            grid[2].kv_transfer_manager.abort_requests(["r"])
            votes.append(status[0])
        return original(status, dst)

    world[2].send_object = send_vote
    if direction == "send":
        values = [output(embedding=i) for i in range(4)]
        _parallel(grid, lambda i, p: p._maybe_send_stage_payload([request()], [values[i]]))
        assert all(HANDLE in v.custom_output for v in values)
        assert peer.kv_transfer_manager.connector.get(0, 1, values[0].custom_output[HANDLE]["key"])[0] == dict(
            embedding=0
        )
    else:
        assert peer.kv_transfer_manager.connector.put(0, 1, KEY, dict(embedding="wire"))[0]
        reqs = [request() for _ in grid]
        _parallel(grid, lambda i, p: p._maybe_recv_stage_payload(reqs[i]))
        assert all(r.prompt["additional_information"]["embedding"] == "wire" for r in reqs)
    assert len(votes) == 1 and all(not p._native_stage_transfer.stats()["failed"] for p in grid)


def test_unrelated_only_claim_never_counts_as_applied(stage):
    tx, rx = stage(0), stage(1)
    assert tx.kv_transfer_manager.connector.put(0, 1, KEY, dict(other="no"))[0]
    req = request(embedding="inline", **{HANDLE: dict(key=KEY)})
    with pytest.raises(PermanentTransferError, match="no requested field") as exc:
        rx._native_stage_transfer.receive(req, retry_seconds=0)
    assert isinstance(exc.value.__cause__, ValueError)
    assert rx._native_stage_transfer.stats()["applied"] == 0


@pytest.mark.parametrize("kind", [KeyboardInterrupt, SystemExit, MemoryError, torch.OutOfMemoryError])
def test_stage_errors_preserve_process_interrupt_and_oom(stage, kind):
    tx = stage(0)

    class Cancel:
        @property
        def custom_output(self):
            raise kind("halt")

    with pytest.raises(kind, match="halt"):
        tx._maybe_send_stage_payload([request()], [Cancel()])


@pytest.mark.parametrize("batch", [False, True])
def test_full_request_failure_releases_poison_for_reused_id(stage, batch):
    rx = stage(1)
    req = request()
    rx._validate_diffusion_kv_metadata = Mock()

    def run(requests, **kwargs):
        rx._native_stage_transfer.receive(requests[0], retry_seconds=0)

    rx._execute_request_list = run
    with pytest.raises(PermanentTransferError):
        if batch:
            new = SimpleNamespace(req=req, request_id="r", diffusion_kv_metadata=None)
            rx.execute_model_batch(SimpleNamespace(scheduled_new_reqs=[new]), od_config=rx.od_config)
        else:
            rx.execute_model(req)
    assert rx._native_stage_transfer.stats()["failed"] == 0
    rx._maybe_recv_stage_payload(request(embedding="fresh"))


def test_kv_only_session_ignores_optional_payload_peer_hint(stage):
    tx = stage(0, outputs=(), connector={"type": "SharedMemoryConnector", "sender_host": "auto"})
    assert tx._native_stage_transfer.stats()["active"] == 0


def _wan_transfer(native, monkeypatch, mode):
    from pathlib import Path

    import yaml

    import vllm_omni
    from vllm_omni.distributed.omni_connectors.utils.config import ConnectorSpec, OmniTransferConfig

    if getattr(native, "NATIVE_NIXL_API_VERSION", None) != 1:
        pytest.skip("Native NIXL requires --features control-zmq")

    from tests.distributed.omni_connectors.test_native_nixl import _sdk

    _sdk(monkeypatch)  # Only the vendor API. Keep real sockets, provider, receipt and worker paths.
    deploy = Path(vllm_omni.__file__).parent / "deploy"
    settings = yaml.safe_load((deploy / f"wan2_2_{mode}_nixl.yaml").read_text())
    edges = {}
    for idx, spec in enumerate(settings["connectors"].values()):
        spec["extra"].update(zmq_port=0, host="127.0.0.1")
        edges[(str(idx), str(idx + 1))] = ConnectorSpec(**spec)
    return OmniTransferConfig(connectors=edges)


@pytest.mark.parametrize("inline", [False, True])
@pytest.mark.parametrize("mode", ["eg", "egd"])
@pytest.mark.parametrize("delivery", ["shm", "rejected", "nixl"])
@pytest.mark.parametrize("with_tensor", [False, True])
def test_wan_receipt_crosses_engine_and_stage_ipc(stage, native, monkeypatch, inline, mode, delivery, with_tensor):
    from dataclasses import replace

    from vllm_omni.diffusion.data import DiffusionOutput
    from vllm_omni.diffusion.diffusion_engine import DiffusionEngine
    from vllm_omni.diffusion.inline_stage_diffusion_client import InlineStageDiffusionClient
    from vllm_omni.diffusion.request import OmniDiffusionRequest
    from vllm_omni.diffusion.stage_diffusion_client import StageDiffusionClient
    from vllm_omni.distributed.omni_connectors.utils.initialization import resolve_omni_kv_config_for_stage
    from vllm_omni.distributed.omni_connectors.utils.serialization import OmniMsgpackDecoder, OmniMsgpackEncoder
    from vllm_omni.engine.orchestrator import Orchestrator
    from vllm_omni.engine.stage_pool import StagePool
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams
    from vllm_omni.model_executor.models.wan2_2.pipeline import WAN2_2_EG_PIPELINE, WAN2_2_EGD_PIPELINE
    from vllm_omni.worker.rust_full import resolve_input_processor

    diffusion_stage_handoff = resolve_input_processor(
        "vllm_omni.model_executor.stage_input_processors.diffusion_disagg.diffusion_stage_handoff"
    )
    spec = WAN2_2_EG_PIPELINE if mode == "eg" else WAN2_2_EGD_PIPELINE
    transfer = _wan_transfer(native, monkeypatch, mode) if delivery == "nixl" else None
    owners = []
    for i, cfg in enumerate(spec.stages):
        conn, src, dst = resolve_omni_kv_config_for_stage(transfer, i)
        if conn is None:
            src, dst = str(min(i, len(spec.stages) - 2)), str(min(i + 1, len(spec.stages) - 1))
        owners.append(
            stage(
                i,
                connector=conn,
                no_peer=delivery == "rejected",
                omni_from_stage=src,
                omni_to_stage=dst,
                engine_input_source=list(cfg.input_sources),
                inputs=cfg.stage_input_payload_keys,
                optional=cfg.stage_input_optional_payload_keys,
                outputs=cfg.stage_output_payload_keys,
            )
        )
    original = {
        "prompt": "snow",
        "prompt_embeds": "obsolete",
        "additional_information": {"prompt_embeds": "obsolete", "latents": "obsolete"},
    }
    req = OmniDiffusionRequest(prompt=original, request_id="external", sampling_params=OmniDiffusionSamplingParams())
    engine = object.__new__(DiffusionEngine)
    engine.post_process_func = None
    engine.od_config = SimpleNamespace(model_class_name=None)
    controller = object.__new__(Orchestrator)
    client_class = InlineStageDiffusionClient if inline else StageDiffusionClient
    controller.stage_pools = [StagePool(i, object.__new__(client_class)) for i in range(len(owners))]
    expected = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    for idx, (tx, rx) in enumerate(zip(owners, owners[1:])):
        field = "latents" if idx else "prompt_embeds"
        custom = {field: expected}
        if not idx:
            custom["wan_conditioning_metadata"] = {"has_image": False}
        result = DiffusionOutput(custom_output=custom, output=torch.ones(1, 3, 4, 4) if with_tensor else None)
        tx._maybe_send_stage_payload([req], [result])
        assert isinstance(result.stage_payload_receipt, bytes)
        [first] = engine.postprocess_output(req, result)
        remote = OmniMsgpackDecoder().decode(OmniMsgpackEncoder().encode(first))
        assert remote.stage_payload_receipt == result.stage_payload_receipt
        kwargs = Orchestrator._diffusion_submit_kwargs(
            controller,
            "external",
            idx,
            SimpleNamespace(engine_input_source=[idx]),
            SimpleNamespace(native_kv_transfer_id=None),
            remote,
        )
        assert kwargs["stage_payload_receipt"] == result.stage_payload_receipt
        assert kwargs["kv_sender_info"] is None
        assert controller._build_payload_sender_info(idx, request_id="external") is None
        [prompt] = diffusion_stage_handoff([remote], original)
        assert (HANDLE in prompt) == (delivery != "rejected")
        req = replace(_stage_message(prompt, inline, streaming=bool(idx), name="external", target=idx + 1, **kwargs))
        rx._maybe_recv_stage_payload(req)
        assert req.stage_payload_receipt is None and req._stage_payload_tag is None
        assert HANDLE not in req.prompt and MARKER not in req.prompt
        torch.testing.assert_close(req.prompt["additional_information"][field], expected)
        assert rx._native_stage_transfer.stats()["claimed"] == int(delivery != "rejected")


@pytest.mark.parametrize("field", ["prompt", "_stage_payload_tag", "stage_payload_receipt", "external_req_id"])
def test_stage_request_replaced_during_claim_fails_across_the_world(stage, field):
    tx = stage(0)
    world = _groups(4)
    receivers = _grid(stage, 1, world=world)
    value = output(embedding=torch.ones(3))
    tx._maybe_send_stage_payload([request()], [value])
    requests = [request(receipt=value.stage_payload_receipt, **value.custom_output) for _ in receivers]
    broadcast = world[2].broadcast_tensor_dict

    def mutate(*args):
        data = broadcast(*args)
        setattr(requests[2], field, None)
        return data

    world[2].broadcast_tensor_dict = mutate
    _parallel(receivers, lambda i, p: p._maybe_recv_stage_payload(requests[i]), failure=True)
    assert receivers[0]._native_stage_transfer.stats()["claimed"] == 1
    assert all(p._native_stage_transfer.stats()["applied"] == 0 for p in receivers)
    assert all(req.prompt is None or "additional_information" not in req.prompt for req in requests)


def test_remote_stage_coverage_rpc_waits_without_a_local_subprocess():
    import asyncio

    from vllm_omni.diffusion.stage_diffusion_client import StageDiffusionClient
    from vllm_omni.distributed.omni_connectors.utils.serialization import OmniMsgpackEncoder

    client = object.__new__(StageDiffusionClient)
    client._proc_manager = None
    client._engine_dead = False
    client._encoder = OmniMsgpackEncoder()
    client._pending_rpcs = set()
    client._rpc_results = {}
    client._send_request = Mock()
    client._drain_responses = Mock()

    async def respond(timeout):
        [key] = client._pending_rpcs
        client._rpc_results[key] = {"stage": 1}

    client._response_poller = SimpleNamespace(poll=respond)
    result = asyncio.run(client.collective_rpc_async("get_omni_connector_coverage", timeout=5))
    assert result == {"stage": 1}
    assert not client._pending_rpcs


def test_nixl_receipt_uses_exact_replica_generation_after_request_reuse(stage, native, monkeypatch):
    from vllm_omni.distributed.omni_connectors.utils.initialization import resolve_omni_kv_config_for_stage

    transfer = _wan_transfer(native, monkeypatch, "eg")
    producer, _, _ = resolve_omni_kv_config_for_stage(transfer, 0)
    consumer, _, _ = resolve_omni_kv_config_for_stage(transfer, 1)
    rx = stage(1, connector=consumer)
    results = []
    for idx in range(2):
        tx = stage(0, connector=producer)
        value = output(embedding=torch.tensor([idx]))
        tx._maybe_send_stage_payload([request()], [value])
        results.append(value)
    left, right = (v.custom_output[HANDLE]["metadata"] for v in results)
    assert left["sender_zmq_port"] != right["sender_zmq_port"]
    assert left["generation"] != right["generation"]
    req = request(receipt=results[0].stage_payload_receipt, **results[0].custom_output)
    req.payload_sender_info = {"host": right["sender_host"], "zmq_port": right["sender_zmq_port"]}
    with pytest.raises(PermanentTransferError, match="unconfigured"):
        rx._native_stage_transfer.receive(req, retry_seconds=0)
    for idx in (1, 0):
        result = results[idx]
        req = request(receipt=result.stage_payload_receipt, **result.custom_output)
        rx._maybe_recv_stage_payload(req)
        assert req.prompt["additional_information"]["embedding"].item() == idx
    # Replaying a previously delivered receipt is not a clean legacy miss.
    replay = request(receipt=results[1].stage_payload_receipt, **results[1].custom_output, embedding="stale")
    with pytest.raises(PermanentTransferError):
        rx._native_stage_transfer.receive(replay, retry_seconds=0.05)
    assert rx._native_stage_transfer.stats()["claimed"] == 2


@pytest.mark.parametrize("rejected", [False, True])
def test_optional_fields_absent_from_native_receipt_are_not_inherited(stage, rejected):
    tx = stage(0, outputs=("embedding", "optional"), no_peer=rejected)
    rx = stage(1, inputs=("embedding", "optional"), optional=("optional",))
    value = output(embedding="current")
    tx._maybe_send_stage_payload([request()], [value])
    req = request(
        receipt=value.stage_payload_receipt,
        optional="stale",
        additional_information={"optional": "obsolete", "other": 7},
        **value.custom_output,
    )
    rx._maybe_recv_stage_payload(req)
    assert "optional" not in req.prompt
    assert req.prompt["additional_information"] == {"other": 7, "embedding": "current"}


@pytest.mark.parametrize("port", [None, 4040])
def test_dynamic_sender_hint_cannot_authorize_a_custom_host(stage, port):
    conn = dict(type="SharedMemoryConnector", sender_host="auto", wakeup_scope=uuid.uuid4().hex)
    if port is not None:
        conn["sender_zmq_port"] = port
    rx = stage(1, connector=conn)
    forged = dict(key=KEY, metadata=dict(sender_host="127.0.0.1", sender_zmq_port=4040))
    with pytest.raises(PermanentTransferError, match="unconfigured sender"):
        rx._native_stage_transfer.receive(request(**{HANDLE: forged}), retry_seconds=0)


@pytest.mark.parametrize("busy", [False, True])
@pytest.mark.parametrize("sentinel", [False, True])
def test_remote_coverage_rpc_death_or_default_deadline(monkeypatch, busy, sentinel):
    import asyncio

    import zmq
    from vllm.v1.engine.exceptions import EngineDeadError

    from vllm_omni.diffusion import stage_diffusion_client
    from vllm_omni.diffusion.stage_diffusion_proc import StageDiffusionProc
    from vllm_omni.distributed.omni_connectors.utils.serialization import OmniMsgpackEncoder

    monkeypatch.setattr(stage_diffusion_client, "_REMOTE_RPC_TIMEOUT_S", 0.01)
    client = object.__new__(stage_diffusion_client.StageDiffusionClient)
    client.stage_id = 0
    client.replica_id = 1
    client._engine_dead = False
    client._proc_manager = None
    client._encoder = OmniMsgpackEncoder()
    client._pending_rpcs = set()
    client._rpc_results = {}
    client._request_socket = Mock()
    if busy:
        client._request_socket.send.side_effect = zmq.Again()
    client._response_socket = Mock()
    if sentinel:
        client._response_socket.recv.return_value = StageDiffusionProc.DIFFUSION_PROC_DEAD
    else:
        client._response_socket.recv.side_effect = zmq.Again()

    async def poll(timeout):
        await asyncio.sleep(0.002)

    client._response_poller = SimpleNamespace(poll=poll)
    with pytest.raises(EngineDeadError if sentinel else TimeoutError):
        asyncio.run(client.collective_rpc_async("get_omni_connector_coverage"))
    assert client._engine_dead is sentinel
    assert not client._pending_rpcs


@pytest.mark.parametrize("atomic", [False, True])
@pytest.mark.parametrize("unread", [False, True])
def test_stale_delivery_and_late_cleanup_cannot_claim_successor(stage, atomic, unread):
    tx = stage(0, atomic=atomic)
    rx = stage(1, atomic=atomic, outputs=("latents",), engine_input_source=[0], omni_from_stage="1", omni_to_stage="2")
    dest = stage(
        2,
        atomic=atomic,
        inputs=("latents",),
        outputs=(),
        engine_input_source=[1],
        omni_from_stage="1",
        omni_to_stage="2",
    )
    first = output(embedding="old")
    tx._maybe_send_stage_payload([request()], [first])
    old = _publication(first, first.custom_output[HANDLE], KEY)
    stale = request(receipt=first.stage_payload_receipt, embedding="stale", **first.custom_output)
    if not unread:
        req = request(receipt=first.stage_payload_receipt, **first.custom_output)
        rx._maybe_recv_stage_payload(req)
        assert req.prompt["additional_information"]["embedding"] == "old"
    for owner in (tx, rx):
        owner.kv_transfer_manager.abort_requests(["r"])
    second = output(embedding="new")
    tx._maybe_send_stage_payload([request()], [second])
    new = _publication(second, second.custom_output[HANDLE], KEY)
    assert old != new
    assert first.custom_output[HANDLE]["size_bytes"] == second.custom_output[HANDLE]["size_bytes"]
    assert tx.kv_transfer_manager.connector.cleanup(old) == unread
    assert not tx.kv_transfer_manager.connector.cleanup(old)
    with pytest.raises(PermanentTransferError, match="not delivered"):
        rx._native_stage_transfer.receive(stale, retry_seconds=0)
    assert rx._native_stage_transfer.stats()["claimed"] == int(not unread)
    latest = request(receipt=second.stage_payload_receipt, **second.custom_output)
    rx._maybe_recv_stage_payload(latest)
    assert latest.prompt["additional_information"]["embedding"] == "new"
    forwarded = output(latents=torch.ones(4))
    rx._maybe_send_stage_payload([latest], [forwarded])
    final = request(receipt=forwarded.stage_payload_receipt, **forwarded.custom_output)
    dest._maybe_recv_stage_payload(final)
    torch.testing.assert_close(final.prompt["additional_information"]["latents"], torch.ones(4))
    # Forwarding a successor neither clears the old failure nor grants
    # publication rights to the request whose own receive failed.
    with pytest.raises(PermanentTransferError, match="already claimed"):
        rx._native_stage_transfer.receive(stale, retry_seconds=0)
    with pytest.raises(PermanentTransferError):
        rx._maybe_send_stage_payload([stale], [output(latents=torch.zeros(4))])


@pytest.mark.parametrize("bad", ["nonce", "wrong_key", "version", "stripped"])
def test_private_stage_key_cannot_be_claimed_as_legacy(stage, bad):
    tx, rx = stage(0), stage(1)
    value = output(embedding="current")
    tx._maybe_send_stage_payload([request()], [value])
    raw = json.loads(value.stage_payload_receipt)
    handle = dict(value.custom_output[HANDLE])
    if bad == "nonce":
        raw["publication"] = "bad"
    elif bad == "wrong_key":
        raw["publication"] = "0" * 32
    elif bad == "version":
        raw["version"] = 2
    receipt = json.dumps(raw).encode()
    handle[MARKER] = hashlib.sha256(receipt).hexdigest()
    if bad == "stripped":
        handle.pop(MARKER)
    malformed = request(receipt=None if bad == "stripped" else receipt, **{HANDLE: handle})
    with pytest.raises(PermanentTransferError):
        rx._native_stage_transfer.receive(malformed, retry_seconds=0)
    assert rx._native_stage_transfer.stats()["claimed"] == 0
    current = request(receipt=value.stage_payload_receipt, **value.custom_output)
    rx._maybe_recv_stage_payload(current)
    assert current.prompt["additional_information"]["embedding"] == "current"


@pytest.mark.parametrize("mutation", ["custom", "payload", "request", "output"])
def test_replaced_sender_before_vote_fails_and_retracts_exact_publication(stage, mutation):
    world = _groups(4)
    owners = _grid(stage, 0, world=world)
    rx = stage(1)
    original = world[0].broadcast_object
    outputs = [[output(embedding=i)] for i in range(4)]
    reqs = [[request()] for _ in range(4)]
    keys = []

    def replace(value, src):
        if isinstance(value, dict) and "handles" in value:
            keys.append(value["handles"]["r"]["key"])
            if mutation == "custom":
                outputs[0][0].custom_output = {"embedding": 0}
            elif mutation == "payload":
                outputs[0][0].custom_output["embedding"] = 12
            elif mutation == "request":
                reqs[0][0] = request()
            else:
                outputs[0][0] = output(embedding=0)
        return original(value, src)

    world[0].broadcast_object = replace
    _parallel(owners, lambda i, p: p._maybe_send_stage_payload(reqs[i], outputs[i]), failure=True)
    [key] = keys
    assert all(HANDLE not in v[0].custom_output for v in outputs)
    assert rx.kv_transfer_manager.connector.get(0, 1, key) is None


@pytest.mark.parametrize("direction", ["send", "receive"])
def test_vote_commit_survives_late_custom_replacement_and_handle_cleanup(stage, direction):
    world = _groups(4)
    index = int(direction == "receive")
    owners = _grid(stage, index, world=world)
    peer = stage(1 - index)
    vote = world[2].send_object
    values = [output(embedding=i) for i in range(4)]
    inputs: list[Any] = []

    def mutate(status, dst):
        if status[0] == "stage send receipts":
            values[2].custom_output = {"other": "late"}
        if status[0] == "stage receive receipt":
            inputs[2].prompt.pop(HANDLE)
        return vote(status, dst)

    world[2].send_object = mutate
    if direction == "send":
        _parallel(owners, lambda i, p: p._maybe_send_stage_payload([request()], [values[i]]))
        assert all(v.custom_output == values[0].custom_output for v in values)
        req = request(receipt=values[2].stage_payload_receipt, **values[2].custom_output)
        peer._maybe_recv_stage_payload(req)
        assert req.prompt["additional_information"]["embedding"] == 0
    else:
        peer._maybe_send_stage_payload([request()], [values[0]])
        inputs.extend(request(receipt=values[0].stage_payload_receipt, **values[0].custom_output) for _ in owners)
        _parallel(owners, lambda i, p: p._maybe_recv_stage_payload(inputs[i]))
        assert all(p._native_stage_transfer.stats()["applied"] == 1 for p in owners)
        assert all(req.prompt == {"additional_information": {"embedding": 0}} for req in inputs)


def test_rpc_deadline_expires_while_request_socket_polls(monkeypatch):
    import asyncio

    import zmq

    from vllm_omni.diffusion import stage_diffusion_client
    from vllm_omni.distributed.omni_connectors.utils.serialization import OmniMsgpackEncoder

    now = [0.0]
    monkeypatch.setattr(stage_diffusion_client, "time", SimpleNamespace(monotonic=lambda: now[0]))
    client = object.__new__(stage_diffusion_client.StageDiffusionClient)
    client._engine_dead = False
    client._proc_manager = None
    client._encoder = OmniMsgpackEncoder()
    client._pending_rpcs = set()
    client._rpc_results = {}
    client._drain_responses = Mock()
    client._request_socket = Mock()
    client._request_socket.send.side_effect = [zmq.Again(), None]

    def oversleep(timeout, event):
        now[0] = 0.011

    client._request_socket.poll.side_effect = oversleep
    with pytest.raises(TimeoutError, match="sending"):
        asyncio.run(client.collective_rpc_async("get_omni_connector_coverage", timeout=0.01))
    client._request_socket.send.assert_called_once()
    assert not client._pending_rpcs


@pytest.mark.parametrize("atomic", [False, True])
@pytest.mark.parametrize("late", ["mixed", "all", "error", "unconsumed_mixed"])
def test_inline_rejection_generation_is_agreed_before_commit(stage, atomic, late):
    tx = stage(0, atomic=atomic, no_peer=True)
    grid = _grid(stage, 1, atomic=atomic)

    def emit(v):
        result = output(embedding=torch.tensor([v]))
        tx._maybe_send_stage_payload([request()], [result])
        assert MARKER in result.custom_output
        return result

    def consume(packets, *, failure=False):
        inputs = [request(receipt=result.stage_payload_receipt, **result.custom_output) for result in packets]
        _parallel(grid, lambda i, p: p._maybe_recv_stage_payload(inputs[i]), failure=failure)
        if failure:
            assert all(MARKER in item.prompt and "additional_information" not in item.prompt for item in inputs)
        else:
            assert all(
                item.prompt["additional_information"]["embedding"].item()
                == packets[i].custom_output["embedding"].item()
                for i, item in enumerate(inputs)
            )

    old = emit(1)
    if late in {"mixed", "all"}:
        consume([old] * 4)
    for owner in [tx, *grid]:
        owner.kv_transfer_manager.abort_requests(["r"])
    fresh = emit(2)
    if late == "error":
        grid[2].device = "invalid-device"
    if late == "all":
        # A duplicate of an entirely inline request has no provider claim.
        # It carries its own bytes and cannot consume a successor's data.
        consume([old] * 4)
        assert all(p._native_stage_transfer.stats()["claimed"] == 0 for p in grid)
    else:
        consume([old] * 4 if late == "error" else [fresh, fresh, old, fresh], failure=True)
    grid[2].device = torch.device("cpu")
    consume([fresh] * 4)
    assert old.stage_payload_receipt != fresh.stage_payload_receipt
    assert tx._native_stage_transfer.stats()["rejected"] == 2


@pytest.mark.parametrize("bad", ["missing", "empty", "previous", "invalid"])
def test_rejected_publication_identity_is_mandatory(stage, bad):
    tx, rx = stage(0, no_peer=True), stage(1)
    result = output(embedding="current")
    tx._maybe_send_stage_payload([request()], [result])
    raw = json.loads(result.stage_payload_receipt)
    assert raw["delivery"] is None and raw["version"] == 3
    if bad == "missing":
        del raw["publication"]
    elif bad == "empty":
        raw["publication"] = ""
    elif bad == "previous":
        raw["version"] = 2
    else:
        raw["publication"] = "x" * 32
    encoded = json.dumps(raw).encode()
    req = request(receipt=encoded, embedding="current", **{MARKER: hashlib.sha256(encoded).hexdigest()})
    with pytest.raises(PermanentTransferError):
        rx._native_stage_transfer.receive(req, retry_seconds=0)
    assert MARKER in req.prompt and "additional_information" not in req.prompt
    assert rx._native_stage_transfer.stats()["claimed"] == 0

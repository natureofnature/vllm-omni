# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Worker→diffusion identity, scoped wire keys and trusted control metadata."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from uuid import uuid4

import pytest
import torch

from tests.diffusion import test_native_stage_payload as stages
from tests.distributed.omni_connectors import test_native_nixl as device
from tests.distributed.omni_connectors import test_ordered_stores as stores
from tests.helpers.runtime import get_open_port
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]
native = stores.native
setup = stores.setup
stage = stages.stage
NIXL = "NixlConnector"
EDGE = (0, 1, 0)


@pytest.fixture(autouse=True)
def active(monkeypatch):
    monkeypatch.setenv(stages.ENV, "rust_full")


def _worker_req(prompt, receipt, frame=None, name="r"):
    return OmniDiffusionRequest._from_stage_message(
        request_id=name,
        prompt=prompt,
        sampling_params=OmniDiffusionSamplingParams(),
        stage_payload_receipt=receipt,
        payload_sender_info=frame,
    )


@pytest.mark.parametrize(
    "provider,atomic", [(stores.SHM, False), (stores.SHM, True), (stores.MC, False), (stores.YR, False), (NIXL, False)]
)
def test_read_from_real_ordered_worker(setup, stage, native, monkeypatch, provider, atomic):
    start, _, _ = setup
    scope = uuid4().hex
    send = {}
    recv = {}
    if provider == NIXL:
        if getattr(native, "NATIVE_NIXL_ORDERED_API_VERSION", None) != 1:
            pytest.skip("requires --features control-zmq")
        device._sdk(monkeypatch)
        send = dict(zmq_port=get_open_port(), host="auto", metadata_query_timeout_ms=500)
        recv = dict(role="receiver", metadata_query_timeout_ms=500)
    elif provider == stores.SHM:
        send = recv = dict(atomic_chunk_shm=atomic)
    tx, _ = start(0, tx=stores._edge(0, provider, **send), streaming=False, scope=scope)
    model = stage(1, connector=dict(type=provider, wakeup_scope=scope, **recv))
    rx = model._native_stage_transfer
    report = tx.worker_source()
    source = rx.authorize_worker(EDGE, (provider, scope), report)
    assert source == rx.authorize_worker(EDGE, (provider, scope), report)
    stream = uuid4().hex
    payload = {"embedding": torch.arange(3, dtype=torch.bfloat16), "meta": {"finished": True}}
    assert stores._send(tx, key=stream, data=native.encode_payload(payload)) == [("delivered", None)]
    original = {"prompt": "text"}
    prompt, receipt = native.StageTransfer._worker_input(original, "r", stream, (*EDGE, 0), source)
    assert original == {"prompt": "text"}
    req = _worker_req(prompt, receipt)
    req.external_req_id = "client-display-id"
    model._maybe_recv_stage_payload(req)
    assert req.request_id == "r" and req.stage_payload_receipt is None
    assert stages.MARKER not in req.prompt
    torch.testing.assert_close(req.prompt["additional_information"]["embedding"], payload["embedding"])
    assert rx.stats()["claimed"] == 1


@pytest.mark.parametrize("problem", ["missing", "unbound", "wrong_request", "changed", "marker", "payload", "scope"])
def test_no_untrusted_input_can_claim_a_worker_frame(setup, stage, native, problem):
    scope, stream = uuid4().hex, uuid4().hex
    start, _, _ = setup
    tx, _ = start(0, tx=stores._edge(0, stores.SHM), streaming=False, scope=scope)
    model = stage(1, connector=dict(type=stores.SHM, wakeup_scope=scope))
    rx = model._native_stage_transfer
    source = rx.authorize_worker(EDGE, (stores.SHM, scope), tx.worker_source())
    assert stores._send(
        tx, key=stream, data=native.encode_payload({"embedding": torch.ones(1), "meta": {"finished": True}})
    ) == [("delivered", None)]
    prompt, receipt = native.StageTransfer._worker_input({}, "r", stream, (*EDGE, 0), source)
    req = _worker_req(prompt.copy(), receipt)
    if problem == "missing":
        req.stage_payload_receipt = None
        req._stage_payload_tag = None
        req.prompt.clear()
    elif problem == "unbound":
        req._stage_payload_tag = None
    elif problem == "wrong_request":
        req = _worker_req(prompt, receipt, name="s")
    elif problem == "changed":
        req.stage_payload_receipt = receipt[:-1]
    elif problem == "marker":
        del req.prompt[stages.MARKER]
    elif problem == "payload":
        req.payload_sender_info = {"host": "forged", "zmq_port": 23456}
    else:
        other = stage(1, connector=dict(type=stores.SHM, wakeup_scope=uuid4().hex))
        with pytest.raises(ValueError):
            other._native_stage_transfer.authorize_worker(EDGE, (stores.SHM, scope), {})
        req = _worker_req(prompt, receipt.replace(scope.encode(), uuid4().hex.encode()))
    with pytest.raises(stages.PermanentTransferError):
        model._maybe_recv_stage_payload(req)
    assert rx.stats()["claimed"] == 0
    model._maybe_recv_stage_payload(_worker_req(prompt, receipt))
    assert rx.stats()["claimed"] == 1


@pytest.mark.parametrize("edge", [(0, 1, 0, 1), (0, 1, 1, 0), (1, 2, 0, 0), (0, 2, 0, 0)])
def test_worker_admission_rejects_wrong_edge_replica_and_sample(setup, stage, native, edge):
    scope = uuid4().hex
    tx, _ = setup[0](0, tx=stores._edge(0, stores.SHM), streaming=False, scope=scope)
    rx = stage(1, connector=dict(type=stores.SHM, wakeup_scope=scope))._native_stage_transfer
    origin = rx.authorize_worker(EDGE, (stores.SHM, scope), tx.worker_source())
    with pytest.raises(ValueError):
        native.StageTransfer._worker_input({}, "r", uuid4().hex, edge, origin)


@pytest.mark.parametrize("corrupt", [False, True])
def test_self_contained_frame_cannot_reach_the_provider(setup, stage, native, corrupt):
    scope = uuid4().hex
    tx, _ = setup[0](0, tx=stores._edge(0, stores.SHM), streaming=False, scope=scope)
    rx = stage(1, connector=dict(type=stores.SHM, wakeup_scope=scope))._native_stage_transfer
    origin = rx.authorize_worker(EDGE, (stores.SHM, scope), tx.worker_source())
    data = native.encode_payload({"embedding": torch.ones(3), "meta": {"finished": torch.tensor(True)}})
    prompt, receipt = native.StageTransfer._worker_input({}, "r", uuid4().hex, (*EDGE, 0), origin, data)
    req = _worker_req(prompt, receipt, b"\xc0" if corrupt else data)
    if corrupt:
        with pytest.raises(stages.PermanentTransferError):
            rx.receive(req)
    else:
        rx.receive(req)
        assert stages.MARKER not in req.prompt
        assert req.payload_sender_info is None
        torch.testing.assert_close(req.prompt["additional_information"]["embedding"], torch.ones(3))
    assert rx.stats()["claimed"] == 0


def test_rank_coverage_uses_session_and_seals_source(setup, stage):
    from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker

    scope = uuid4().hex
    tx, _ = setup[0](0, tx=stores._edge(0, stores.SHM), streaming=False, scope=scope)
    model = stage(1, connector=dict(type=stores.SHM, wakeup_scope=scope))
    worker = object.__new__(DiffusionWorker)
    worker.rank = 0
    worker.od_config = model.od_config
    worker.od_config.model_stage = "dit"
    worker.od_config.num_gpus = 1
    worker.model_runner = model
    (report,) = worker.get_omni_connector_coverage()["worker_reports"]
    assert report["model_stage"] == "dit" and report["size"] == 1
    assert report["deployment"]["inputs"] == ["embedding"]
    assert report["deployment"]["endpoint"] and not report["deployment"]["authorized"]
    (sealed,) = worker.authorize_ordered_stage_source(EDGE, (stores.SHM, scope), tx.worker_source())["worker_reports"]
    assert sealed["rank"] == 0 and sealed["deployment"]["authorized"]
    assert isinstance(sealed["origin"], bytes)
    with pytest.raises(RuntimeError):
        worker.authorize_ordered_stage_source(EDGE, (stores.SHM, uuid4().hex), {})
    (again,) = worker.authorize_ordered_stage_source(EDGE, (stores.SHM, scope), tx.worker_source())["worker_reports"]
    assert again == sealed


@pytest.mark.parametrize("provider", [stores.SHM, stores.MC, stores.YR])
def test_worker_binding_requires_matching_endpoint_evidence(setup, stage, provider):
    scope = uuid4().hex
    tx, _ = setup[0](0, tx=stores._edge(0, provider), streaming=False, scope=scope)
    rx = stage(1, connector=dict(type=provider, wakeup_scope=scope))._native_stage_transfer
    report = tx.worker_source()
    bad = [
        {},
        dict(report, source=1),
        dict(report, target=0),
        dict(report, name="other"),
        dict(report, scope=uuid4().hex),
        dict(report, shared_sha256="bad"),
        dict(report, shared_sha256="0" * 64),
        dict(report, async_chunk=True),
    ]
    if provider == stores.SHM:
        bad.append(dict(report, atomic=True))
    for invalid in bad:
        with pytest.raises((TypeError, ValueError, KeyError)):
            rx.authorize_worker(EDGE, (provider, scope), invalid)
        assert not rx.deployment()["authorized"]
    rx.authorize_worker(EDGE, (provider, scope), report)
    assert rx.deployment()["authorized"]


def test_no_partial_rank_seal_after_rejected_nixl_contact(setup, stage, native, monkeypatch):
    if getattr(native, "NATIVE_NIXL_ORDERED_API_VERSION", None) != 1:
        pytest.skip("requires --features control-zmq")
    device._sdk(monkeypatch)
    scope = uuid4().hex
    link = stores._edge(0, NIXL, host="auto", zmq_port=get_open_port(), metadata_query_timeout_ms=500)
    tx, _ = setup[0](0, tx=link, streaming=False, scope=scope)
    valid = tx.worker_source()
    stale = dict(valid, bound=dict(valid["bound"], incarnation=uuid4().hex))
    receivers = []
    for rank, world in enumerate(stages._groups(2)):
        world.ranks = [0, 1]
        world.rank = rank
        tp = SimpleNamespace(rank=rank, rank_in_group=rank, world_size=2, ranks=[0, 1])
        model = stage(
            1,
            connector=dict(type=NIXL, wakeup_scope=scope, role="receiver", metadata_query_timeout_ms=500),
            groups={"world": world, "tp": tp},
            parallel=SimpleNamespace(tensor_parallel_size=2, sequence_parallel_size=1),
        )
        receivers.append(model._native_stage_transfer)
    with ThreadPoolExecutor(max_workers=2) as pool:

        def run(reports):
            return [
                pool.submit(receiver.authorize_worker, EDGE, (NIXL, scope), report)
                for receiver, report in zip(receivers, reports, strict=True)
            ]

        for pair in ([valid, {}], [valid, stale], [stale, stale]):
            futures = run(pair)
            assert all(f.exception(timeout=6) is not None for f in futures)
            assert not any(r.deployment()["authorized"] for r in receivers)
        jobs = run([valid, valid])
        assert jobs[0].result(timeout=6) == jobs[1].result(timeout=6)
        assert all(r.deployment()["authorized"] for r in receivers)


def _ordered(stage, setup, provider=stores.SHM, **config):
    scope = uuid4().hex
    tx, _ = setup[0](0, tx=stores._edge(0, provider), streaming=False, scope=scope)
    model = stage(1, connector=dict(type=provider, wakeup_scope=scope), **config)
    origin = model._native_stage_transfer.authorize_worker(EDGE, (provider, scope), tx.worker_source())
    return tx, model, origin


def _input(native, origin, stream, frame=None, prompt=None):
    staged, receipt = native.StageTransfer._worker_input(prompt or {}, "r", stream, (*EDGE, 0), origin, frame)
    return _worker_req(staged, receipt, frame)


@pytest.mark.parametrize("inline", [True, False])
@pytest.mark.parametrize("finished", [None, False, 1, torch.tensor(False), torch.tensor([True])])
def test_only_terminal_full_frames_are_applied(setup, stage, native, inline, finished):
    tx, model, origin = _ordered(stage, setup)
    rx = model._native_stage_transfer
    stream = uuid4().hex
    data = {"embedding": torch.ones(1)}
    if finished is not None:
        data["meta"] = {"finished": finished}
    frame = native.encode_payload(data)
    if not inline:
        assert stores._send(tx, key=stream, data=frame) == [("delivered", None)]
    req = _input(native, origin, stream, frame if inline else None)
    original = req.stage_payload_receipt
    for _ in range(2):
        with pytest.raises(stages.PermanentTransferError):
            rx.receive(req, retry_seconds=0.1)
    assert req.stage_payload_receipt == original
    assert rx.stats()["claimed"] == int(not inline)
    assert rx.stats()["applied"] == 0


@pytest.mark.parametrize("location", ["nested", "top", "both"])
@pytest.mark.parametrize("mode", ["miss", "incomplete", "no_optional"])
def test_caller_fields_cannot_supply_a_missing_worker_frame_or_field(setup, stage, native, location, mode):
    tx, model, origin = _ordered(stage, setup, inputs=("embedding", "optional"), optional=("optional",))
    rx = model._native_stage_transfer
    stream = uuid4().hex
    stale = {"embedding": torch.tensor(99), "optional": "stale"}
    prompt = {} if location == "nested" else stale.copy()
    if location != "top":
        prompt["additional_information"] = stale
    req = _input(native, origin, stream, prompt=prompt)
    if mode != "miss":
        payload = {"optional": "new"} if mode == "incomplete" else {"embedding": torch.tensor(42)}
        frame = native.encode_payload(dict(payload, meta={"finished": True}))
        assert stores._send(tx, key=stream, data=frame) == [("delivered", None)]
    if mode == "no_optional":
        rx.receive(req, retry_seconds=0.2)
        assert req.prompt["additional_information"] == {"embedding": torch.tensor(42)}
        assert "optional" not in req.prompt
        if location != "nested":
            assert req.prompt["embedding"].item() == 42
    else:
        with pytest.raises(stages.PermanentTransferError):
            rx.receive(req, retry_seconds=0.05)
        assert stages.MARKER in req.prompt
        assert rx.stats()["applied"] == 0
    assert rx.stats()["claimed"] == int(mode != "miss")
    assert stale["optional"] == "stale"


@pytest.mark.parametrize("swap_on_read", [1, 2, 3])
def test_same_request_valid_replacement_cannot_steal_a_worker_frame(setup, stage, native, swap_on_read):
    _, model, origin = _ordered(stage, setup)
    rx = model._native_stage_transfer
    first, second = [
        _input(native, origin, uuid4().hex, native.encode_payload({"embedding": v, "meta": {"finished": True}}))
        for v in (11, 22)
    ]

    class Switch:
        calls = 0

        def __init__(self):
            self.request_id = "r"
            self.prompt = first.prompt.copy()
            self.stage_payload_receipt = first.stage_payload_receipt
            self._stage_payload_tag = first._stage_payload_tag

        @property
        def payload_sender_info(self):
            self.calls += 1
            if self.calls == swap_on_read:
                self.prompt.update(second.prompt)
                self.stage_payload_receipt = second.stage_payload_receipt
                self._stage_payload_tag = second._stage_payload_tag
            return first.payload_sender_info if self.calls <= swap_on_read else second.payload_sender_info

    req = Switch()
    with pytest.raises(stages.PermanentTransferError):
        rx.receive(req)
    assert req.prompt == second.prompt and req.stage_payload_receipt == second.stage_payload_receipt
    assert rx.stats()["applied"] == 0
    rx.receive(second)
    assert second.prompt["additional_information"] == {"embedding": 22}


@pytest.mark.parametrize("provider", [stores.MC, stores.YR])
@pytest.mark.parametrize("action", ["timeout", "abort", "corrupt", "inline"])
def test_store_read_retires_the_exact_ordered_key(setup, stage, native, provider, action):
    import time

    from tests.distributed.omni_connectors.test_native_stores import _wait_retired

    tx, model, origin = _ordered(stage, setup, provider)
    rx = model._native_stage_transfer
    sdk = setup[1 if provider == stores.MC else 2]
    endpoint = model.kv_transfer_manager.connector
    stream = uuid4().hex
    frame = native.encode_payload({"meta": {"finished": True}, "embedding": 13})
    payload = b"\xc1" if action == "corrupt" else frame
    assert stores._send(tx, key=stream, data=payload) == [("delivered", None)]
    (physical,) = sdk.data
    req = _input(native, origin, stream, frame if action == "inline" else None)
    if action == "corrupt":
        for _ in range(2):
            with pytest.raises(stages.PermanentTransferError):
                rx.receive(req, retry_seconds=1)
        assert endpoint.health()["outstanding_reads"] == 0
    else:
        sdk.block_read = True
        with ThreadPoolExecutor(max_workers=1) as pool:
            if action == "inline":
                # Even a separate call with this logical key must survive
                # an inline delivery. An incorrect abandon would cancel it.
                assert endpoint.put(0, 1, physical, 42)[0]
                work = pool.submit(endpoint.get_with_deadline, 0, 1, physical, deadline=time.monotonic() + 3)
            else:
                work = pool.submit(rx.receive, req, retry_seconds=0.3)
            try:
                assert sdk.entered.wait(1)
                if action == "inline":
                    rx.receive(req)
                    assert not work.done()
                    assert endpoint.health()["abandoned_reads"] == 0
                    assert req.prompt["additional_information"] == {"embedding": 13}
                else:
                    if action == "abort":
                        model.kv_transfer_manager.abort_requests(["r"])
                    with pytest.raises(stages.PermanentTransferError):
                        work.result(timeout=2)
                    assert endpoint.health()["abandoned_reads"] == 1
                    assert rx.stats()["applied"] == 0
            finally:
                sdk.resume.set()
            if action == "inline":
                assert work.result(timeout=2) == (42, 1)
        _wait_retired(endpoint)
    assert len(sdk.reads) == 1
    if action != "inline":
        key = sdk.reads[0][0]
        assert (key if isinstance(key, str) else key[0]) == physical


@pytest.mark.parametrize(
    "provider,alternative",
    [
        (stores.MC, dict(master="127.0.0.1:50099")),
        (stores.MC, dict(metadata_server="http://127.0.0.1:8099/metadata")),
        (stores.YR, dict(port=35333)),
    ],
)
def test_worker_binding_checks_the_receiving_backend(setup, stage, provider, alternative):
    scope = uuid4().hex
    tx, _ = setup[0](0, tx=stores._edge(0, provider), streaming=False, scope=scope)
    model = stage(1, connector=dict(type=provider, wakeup_scope=scope, **alternative))
    rx = model._native_stage_transfer
    with pytest.raises(ValueError, match="identity mismatch"):
        rx.authorize_worker(EDGE, (provider, scope), tx.worker_source())
    assert not rx.deployment()["authorized"]
    assert model.kv_transfer_manager.connector.health()["gets"] == 0


@pytest.mark.parametrize("problem", ["stream", "inline", "replacement"])
@pytest.mark.parametrize("atomic", [False, True])
def test_disagreeing_worker_receipts_fail_before_one_leader_claim(setup, stage, native, problem, atomic):
    world = stages._groups(4)
    receivers = stages._grid(stage, 1, world=world, atomic=atomic)
    routes = [model._native_stage_transfer for model in receivers]
    scope = routes[0].deployment()["scope"]
    tx, _ = setup[0](0, tx=stores._edge(0, stores.SHM, atomic_chunk_shm=atomic), streaming=False, scope=scope)
    report = tx.worker_source()
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(rx.authorize_worker, EDGE, (stores.SHM, scope), report) for rx in routes]
        origins = {job.result(timeout=6) for job in jobs}
    (origin,) = origins
    stream = uuid4().hex
    valid = native.encode_payload({"meta": {"finished": True}, "embedding": torch.tensor(42)})
    assert stores._send(tx, key=stream, data=valid) == [("delivered", None)]
    requests = [_input(native, origin, stream) for _ in routes]
    if problem == "stream":
        requests[1] = _input(native, origin, uuid4().hex)
    elif problem == "inline":
        requests[1] = _input(native, origin, stream, valid)
    else:
        send = world[1].send_object

        def swap(value, dst):
            if value[0] == "stage receive admission":
                replacement = _input(native, origin, uuid4().hex)
                requests[1].__dict__.update(replacement.__dict__)
            send(value, dst)

        world[1].send_object = swap

    def receive(i, receiver):
        receiver.receive(requests[i], retry_seconds=0.3)

    stages._parallel(routes, receive, failure=True)
    assert all(rx.stats()["claimed"] == rx.stats()["applied"] == 0 for rx in routes)
    assert all(req.stage_payload_receipt is not None for req in requests)
    if problem == "replacement":
        world[1].send_object = send
    requests = [_input(native, origin, stream) for _ in routes]
    stages._parallel(routes, receive)
    assert [rx.stats()["claimed"] for rx in routes] == [1, 0, 0, 0]
    for req in requests:
        assert req.prompt["additional_information"]["embedding"].item() == 42

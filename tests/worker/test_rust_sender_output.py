# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Real AR sampling and vLLM worker output consumption with both scheduler modes."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from types import SimpleNamespace
from uuid import uuid4

import pytest
import torch
from vllm.v1.executor.multiproc_executor import WorkerProc
from vllm.v1.executor.uniproc_executor import UniProcExecutor

from tests.worker import test_rust_request_handoff as bridge
from tests.worker import test_rust_sender as sender
from vllm_omni.worker.native_output_worker import NativeAsyncOutput
from vllm_omni.worker.rust_sender import SenderOutput
from vllm_omni.worker.staged_writes import StagedWrites

native = sender.native
two_request_ar_runner = bridge.two_request_ar_runner
pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _worker_result(staged, asynchronous):
    """Run vLLM's output path. End the copy loop after its first entry."""
    processor = object.__new__(WorkerProc)
    processor.worker = SimpleNamespace()
    processor.use_async_scheduling = asynchronous
    replies: list = []
    queue: list = []
    processor.worker_response_mq = SimpleNamespace(enqueue=replies.append)
    processor.async_output_queue = SimpleNamespace(put=queue.append, get=iter(queue).__next__)
    processor.handle_output(staged, call_id=17)
    if asynchronous:
        assert not replies and queue == [(17, staged)]
        with ThreadPoolExecutor(max_workers=1) as pool, pytest.raises(StopIteration):
            pool.submit(processor.async_output_busy_loop).result(timeout=5)
    call_id, status, value = replies[0]
    assert call_id == 17 and status is WorkerProc.ResponseStatus.SUCCESS, value
    return value


def _encoder_step(ar, monkeypatch, worker):
    step, _ = bridge._runner_step(ar, monkeypatch, worker)
    ar.model_state.intermediate_buffer = SimpleNamespace(buffers=[{}, {}])
    ar.device = None
    originals = [sender._full_encoder_output() for _ in range(2)]
    assert not torch.equal(*(row["hidden_states"]["output"] for row in originals))
    hidden = torch.cat([row["hidden_states"]["output"] for row in originals])
    roles = torch.cat([row["meta"]["token_role_ids"] for row in originals])
    (layout,) = originals[0]["kv_metadata"]
    payload = {
        "hidden_states": {"output": hidden},
        "meta": {"token_role_ids": roles[:, None]},
        "embed": {key: [row["embed"][key] for row in originals] for key in ("embedding", "speech_feat")},
        f"kv_metadata.{layout}": [row["kv_metadata"][layout] for row in originals],
    }
    ar._full_graph_step_output = lambda *a, **kw: SimpleNamespace(text_hidden_states=hidden, multimodal_outputs=payload)
    ar.model_state.postprocess_model_output = lambda output, *args: (
        output.text_hidden_states,
        output.multimodal_outputs,
    )
    sampler = bridge.steps.SamplerOutput(
        torch.tensor([[1], [2]]), None, None, torch.ones(2, dtype=torch.long), torch.zeros(2)
    )
    ar.sample.return_value = sampler, sampler.num_sampled, sampler.num_rejected
    for rid in ("a", "b"):
        req = sender._request()
        req.req_id = rid
        req.external_req_id = uuid4().hex
        req.prompt_token_ids = [1, 2, 3, 4]
        req.additional_information = {"omni_return_stage_payload": True}
        step.scheduled_new_reqs.append(req)
    assert ar.execute_model(step) is None
    staged = ar.sample_tokens(None)
    return staged, originals


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("width", [1, 2])
def test_actual_sampler_and_worker_copy_modes(native, monkeypatch, two_request_ar_runner, asynchronous, width):
    with ExitStack() as stack:
        config = sender.sender_config(width)
        config.model_config.engine_output_type = "latent"
        config.scheduler_config.async_scheduling = asynchronous
        config.kv_transfer_config = None
        executor, ranks = sender.workers(stack, monkeypatch, config)
        worker = ranks[0]
        plane = worker._omni_data_plane
        worker._staged_writes = StagedWrites()
        worker._native_request_edge = None
        events: list = []
        if width > 1:
            sender.start(executor)
        else:
            plane.set_omni_connector_output_sink(events.append)
            plane.start()
        ar = two_request_ar_runner
        staged, originals = _encoder_step(ar, monkeypatch, worker)
        if width > 1:
            assert isinstance(staged, SenderOutput)
            assert not plane.coverage()["producer"]["built"]
            result = _worker_result(staged, asynchronous)
        else:
            stack.callback(ar._native_output_materializer.close)
            assert isinstance(staged, NativeAsyncOutput)
            driver = SimpleNamespace(driver_worker=SimpleNamespace(sample_tokens=lambda: staged))
            returned = UniProcExecutor.collective_rpc(
                driver, "sample_tokens", non_block=asynchronous, single_value=True
            )
            result = returned.result() if asynchronous else returned
        assert result.sampled_token_ids == [[1], [2]]
        assert result.inter_stage_outputs is None
        step = SimpleNamespace(data_plane_terminal_req_ids={"a", "b"}, finished_req_ids={"a", "b"})
        ar._prepare_native_data_plane(step)
        plane._producer.drain_outputs()
        events.append(plane.get_omni_connector_output())
        assert all(not event.permanent_send_failures for event in events)
        assert sum(len(event.stage_payloads) for event in events) == 2
        frames = {rid: frame for event in events for rid, frame in event.stage_payloads.items()}
        for rid, row in zip(("a", "b"), originals, strict=True):
            received = native.decode_payload(frames[rid])
            torch.testing.assert_close(
                received["encoder_output"]["hidden_states"]["output"], row["hidden_states"]["output"]
            )
        assert not plane.get_omni_connector_output().stage_payloads

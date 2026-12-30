# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""MiniCPM session appends through the production scheduler and worker admission."""

from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest
from vllm import SamplingParams
from vllm.v1.engine.core_client import _with_packed_prompt
from vllm.v1.request import RequestStatus
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder

from tests.engine import test_duplex_orchestrator as duplex
from tests.worker import test_rust_full as full
from tests.worker import test_rust_ming_flash as flash
from tests.worker import test_rust_minicpm_language as mini
from tests.worker import test_rust_tp_sources as ranks
from vllm_omni.core.sched.omni_ar_scheduler import OmniARScheduler
from vllm_omni.engine import OmniEngineCoreRequest
from vllm_omni.engine.stage_engine_core_proc import StageEngineCoreProc
from vllm_omni.model_executor.models.minicpmo_4_5.duplex import plugin as model
from vllm_omni.model_executor.models.minicpmo_5_5.duplex.plugin import MiniCPMO55DuplexPlugin
from vllm_omni.outputs import OmniModelRunnerOutput
from vllm_omni.request import OmniRequest

native = mini.native
pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.asyncio
@pytest.mark.parametrize("profile", ["minicpmo_4_5", "minicpmo_5_5_audio"])
@pytest.mark.parametrize("tp", [False, True])
async def test_registered_duplex_appends_and_final_stop(native, monkeypatch, profile, tp):
    monkeypatch.setenv("VLLM_OMNI_MINICPMO_5_5_SESSION_MODE", "duplex")
    if tp:
        deployed = "minicpmo_4_5_8x4090" if profile == "minicpmo_4_5" else profile
        _, configs = ranks._configs(deployed, False)
    else:
        local, transfer = mini._stages(profile, True)
        configs = mini._project(local, transfer)
    cfg = configs[0]
    cfg.model_config.max_model_len = 4096
    cfg.use_v2_model_runner = True
    scheduler = flash._scheduler(cfg, OmniARScheduler)
    scheduler.structured_output_manager = SimpleNamespace(should_advance=lambda *args, **kwargs: False)
    assert scheduler._native_data_plane and not scheduler._native_resumable
    core = object.__new__(StageEngineCoreProc)
    core.mm_receiver_cache = core.request_block_hasher = core.prefix_hash_config = None
    core.vllm_config = cfg
    cfg.lora_config = cfg.watermark_config = None
    cfg.aux_output_config = SimpleNamespace(object_key_prefix=None)

    def admit(wire):
        packet = MsgpackEncoder().encode(_with_packed_prompt(wire))
        decoded = MsgpackDecoder(OmniEngineCoreRequest).decode(packet)
        assert decoded.payload_sender_info == wire.payload_sender_info
        request, _ = core.preprocess_add_request(decoded)
        assert isinstance(request, OmniRequest)
        return request

    reference = np.full(16000, 0.03, dtype=np.float32)
    monkeypatch.setattr(model, "resolve_ref_audio", AsyncMock(return_value=(reference, 16000)))
    plugin = MiniCPMO55DuplexPlugin(duplex._encode_audio) if profile.endswith("audio") else None
    orch, clients, rpc, _ = duplex._build(stages=3, plugin=plugin)
    with ExitStack() as stack:
        if tp:
            executor, workers = ranks._simulate(monkeypatch, stack, cfg)
            ranks.sender.start(executor)
            runners = [w.model_runner for w in workers]
            assert len(runners) == (4 if profile == "minicpmo_4_5" else 2)
        else:
            runner = full._runner(full._plane(cfg, stack))
            runner.vllm_config = cfg
            runner.model_config = cfg.model_config
            runners = [runner]
        try:
            orch.stage_pools[0]._stage_vllm_config = cfg
            # No pretrained tokenizer on this CPU fixture. Supply a unit
            # terminator as a deployment sampling default instead.
            clients[0].default_sampling_params = SamplingParams(stop_token_ids=[9308])
            await duplex._open(orch, rpc, extra_body={"ref_audio": "fixture"})
            owners = set()
            for seq in (1, 2):
                await duplex._submit(orch, duplex._append_audio())
                assert len(clients[0].add_request_calls) == seq
                wire = clients[0].add_request_calls[-1][0]
                owners.add((wire.request_id, wire.external_req_id))
                req = admit(wire)
                scheduler.add_request(req)
                scheduled = scheduler.schedule()
                (fresh,) = scheduled.scheduled_new_reqs
                assert fresh.external_req_id == wire.external_req_id
                assert fresh.resumable and not scheduled.chunk_commits
                fields = fresh.model_intermediate_buffer["duplex"]
                assert fields["seq"] == seq and fields["payload"] and fields["session_config"]
                assert fields["runtime_config"]["ref_audio_data"]
                for runner in runners:
                    runner._prepare_native_data_plane(scheduled)
                token = req.sampling_params.stop_token_ids[0]
                result = OmniModelRunnerOutput(
                    req_ids=[req.request_id], sampled_token_ids=[[token]], sampled_token_ids_materialized=True
                )
                scheduler.update_from_output(scheduled, result)
                assert scheduler.requests[req.request_id].status == RequestStatus.WAITING_FOR_STREAMING_REQ
            assert len(owners) == 1
            wire.resumable = False
            scheduler.add_request(admit(wire))
            final = scheduler.schedule()
            assert not final.chunk_commits
            for runner in runners:
                runner._prepare_native_data_plane(final)
                assert runner._omni_data_plane.coverage()["quiescent"]
            assert not scheduler.requests
            for flag in (True, False):
                wire.resumable = flag
                wire.payload_sender_info = {"source_host": "127.0.0.1", "source_port": 51099}
                with pytest.raises(ValueError, match="worker payloads"):
                    admit(wire)
        finally:
            await orch.session_manager.shutdown()

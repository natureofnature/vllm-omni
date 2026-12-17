import base64,json,pytest
from vllm_omni.benchmarks.duplex import omni_duplex_eval_runner as runner
from vllm_omni.benchmarks.duplex.omni_duplex_eval_dataset import DuplexSample
decisions=[[(1000, 'listen'), (2000, 'listen'), (3000, 'listen'), (4000, 'listen'), (5000, 'listen'), (6000, 'speak'), (7000, 'speak'), (8000, 'speak'), (9000, 'listen'), (10000, 'listen'), (11000, 'listen'), (12000, 'listen'), (13000, 'listen'), (14000, 'listen'), (15000, 'listen'), (16000, 'listen'), (17000, 'listen'), (18000, 'listen'), (19000, 'listen'), (20000, 'listen'), (21000, 'listen'), (22000, 'listen'), (23000, 'listen'), (24000, 'listen'), (25000, 'listen'), (26000, 'listen'), (27000, 'listen'), (28000, 'listen'), (29000, 'listen'), (30000, 'listen'), (31000, 'listen'), (32000, 'listen'), (33000, 'listen'), (34000, 'listen'), (35000, 'listen')], [(1000, 'listen'), (2000, 'listen'), (3000, 'listen'), (4000, 'listen'), (5000, 'listen'), (6000, 'speak'), (7000, 'speak'), (8000, 'speak'), (9000, 'listen'), (10000, 'listen'), (11000, 'listen'), (12000, 'listen'), (13000, 'listen'), (14000, 'listen'), (15000, 'listen'), (16000, 'listen'), (17000, 'listen'), (18000, 'listen'), (19000, 'listen'), (20000, 'listen'), (21000, 'listen'), (22000, 'listen'), (23000, 'listen'), (24000, 'listen'), (25000, 'listen'), (26000, 'listen'), (27000, 'listen'), (28000, 'listen'), (29000, 'listen'), (30000, 'listen'), (31000, 'listen'), (32000, 'listen'), (33000, 'listen'), (34000, 'listen'), (35000, 'listen')]]
@pytest.mark.asyncio
@pytest.mark.parametrize("trace", [0, 1])
async def test_input_clock_replays_whole_units_and_excludes_drain_silence(tmp_path, monkeypatch, trace):
    disconnect=False
    import websockets

    from vllm_omni.benchmarks.duplex.omni_duplex_eval_serving import OmniDuplexEvalSampleRequest
    from vllm_omni.benchmarks.patch import patch

    appends = []
    connections = []

    async def handler(ws):
        connections.append(1)
        async for raw in ws:
            event = json.loads(raw)
            if event["type"] == "session.update":
                assert event["session"]["extra_body"]["clock"] == "input"
                caps = {
                    "required_input_modalities": ["audio"],
                    "optional_input_modalities": ["video"],
                    "chunk_period_ms": 1000,
                }
                await ws.send(json.dumps({"type": "session.created", "session": {"capabilities": caps}}))
            elif event["type"] == "input_audio_buffer.append":
                appends.append(event)
                if disconnect:
                    await ws.close()
                    return
                if len(appends) == 1:
                    await ws.send(json.dumps({"type": "input_audio_buffer.speech_started"}))
                unit = {"end_ms": event["audio_end_ms"], "decision": decisions[trace][len(appends)-1][1]}
                await ws.send(json.dumps({"type": "input_audio_buffer.processed", "units": [unit]}))
            elif event["type"] == "session.close":
                await ws.send(json.dumps({"type": "session.closed"}))
                return
            else:
                assert event["type"] != "input_audio_buffer.commit"

    monkeypatch.setattr(runner, "_COMPLETION_SETTLE_S", 0.01)
    sample = DuplexSample("sample", "PR_correction", "pr", "correction", tmp_path / "v", tmp_path / "a")
    pcm = b"\1\0" * (16000*8)
    prepared = runner.PreparedSample(pcm, ((0.0, b"jpeg"),), 8.0, None, None)
    monkeypatch.setattr(patch, "prepare_duplex_eval_sample", lambda _: prepared)
    async with websockets.serve(handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        request = patch.MixRequestFuncInput(
            api_url=f"ws://127.0.0.1:{port}/v1/realtime?duplex=1",
            model="mock",
            prompt="",
            prompt_len=1,
            output_len=1,
            request_id="test",
            extra_body={"clock": "input"},
        )
        request.duplex_eval_sample = OmniDuplexEvalSampleRequest(
            prompt="", prompt_len=1, expected_output_len=1, sample=sample, response_root=tmp_path
        )
        result = await patch._async_request_duplex_eval(request, pbar=None)

    assert base64.b64decode(appends[0]["audio"]) == pcm[:32000]
    assert appends[0]["video_frames"] == [base64.b64encode(b"jpeg").decode()]
    metrics = result.duplex_session_metrics
    assert metrics["units_expected"] == 8
    if disconnect:
        assert not result.success and result.error
        assert metrics["units_completed"] == 0
        assert metrics["units_missed"] == 1
    else:
        assert base64.b64decode(appends[8]["audio"]) == bytes(32000)
        assert result.success and not result.error
        assert metrics["units_completed"] == 8

    assert len(connections)==1 and len(appends)==9, (len(connections),len(appends))
    print("GPU receipt replay",trace,"sessions",len(connections),"appends",len(appends),"counted units",metrics["units_completed"],"terminal",decisions[trace][8])

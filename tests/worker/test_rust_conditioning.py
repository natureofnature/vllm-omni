# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Full-utterance conditioning, ownership and request-local failure parity."""

import uuid
from contextlib import ExitStack
from types import SimpleNamespace

import pytest
import torch

from tests.worker.test_rust_audio_codecs import _codec, _configuration, _hook, _request_info
from tests.worker.test_rust_full import _plane, _until
from tests.worker.test_rust_producer import _output
from tests.worker.test_rust_qwen3_tts import _equal
from vllm_omni.config.pipeline_registry import resolve_pipeline_config
from vllm_omni.config.stage_config import _select_processor_funcs
from vllm_omni.core.sched.output import OmniChunkRecvHandle

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
INDEX = ["indextts2", "indextts2_5"]
CONFUCIUS = "confucius4_tts"
PROFILES = [*INDEX, CONFUCIUS]


@pytest.fixture
def native(monkeypatch):
    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", "rust_full")
    return pytest.importorskip("_omni_shm")


def _meta(key, use_latent=True, value=1):
    data = {
        "style": torch.full((1, 4), float(value)),
        "ref_mel": torch.full((1, 3, 8), float(value)),
    }
    if key == CONFUCIUS:
        data.update(text_token_ids=torch.tensor([1, 2, 3]), condition_vector=torch.full((1, 3), float(value)))
    else:
        data.update(S_ref=torch.full((1, 3, 2), float(value)), duration_factor=value / 2, use_gpt_latent=use_latent)
    return data


def _request(tokens, seed=123):
    request = _request_info()
    request.output_token_ids = list(tokens)
    request.sampling_params.seed = seed
    request.sampling_params.stop_token_ids = [8193]
    return request


def _compare(native, key, row, req):
    builder, reference = _codec(native, key, {}, False)
    actual = builder.build(row, req, True, 0)
    expected = reference(None, row, req)
    _equal(actual, expected)
    if actual is not None:
        _equal(native.decode_payload(native.encode_payload(actual)), expected)
    return actual


@pytest.mark.parametrize("key", INDEX)
@pytest.mark.parametrize("seed", [None, 0, 177])
@pytest.mark.parametrize("latent", [False, True])
@pytest.mark.parametrize("nested", [False, True])
def test_index_aligned_stop_duration_and_owned_copies(native, key, seed, latent, nested):
    meta = _meta(key, latent)
    meta["duration_factor"] = "1.25" if nested else None
    codes = torch.tensor([[6], [7], [8193], [9]], dtype=torch.int32)
    states = torch.arange(20, dtype=torch.float16).reshape(1, 4, 5)
    if nested:
        row = {"meta": meta, "codes": {"mel": codes}, "hidden_states": {"latent": states}}
    else:
        row = {f"meta.{name}": value for name, value in meta.items()}
        row.update({"codes.mel": codes.T, "hidden_states.latent": states[0]})
    req = _request([15, 19, 25, 8193, 99], seed)
    packet = _compare(native, key, row, req)
    assert packet["mel_codes"].tolist() == ([[6, 7]] if latent else [[15, 19, 25]])
    assert ("seed" in packet) == (seed is not None)
    for name in ("S_ref", "ref_mel", "style"):
        assert packet[name].device.type == "cpu" and packet[name].is_contiguous()
        assert packet[name].data_ptr() != meta[name].data_ptr()
    codes.fill_(0)
    states.fill_(0)
    assert packet["mel_codes"].count_nonzero() > 0
    if latent:
        assert packet["latent"].shape == (1, 2, 5) and packet["latent"].count_nonzero() > 0


@pytest.mark.parametrize("tokens", [[8192, 3, 8199, 8193, 4], [8192, 8193], [8193], [8192], [-1, 4], [1] * 1518])
@pytest.mark.parametrize("seed", [None, 9])
def test_confucius_sanitizes_semantic_codes_before_conditioning(native, tokens, seed, caplog):
    metadata = _meta(CONFUCIUS)
    row = {"meta": metadata} if tokens[0] != 8193 else {}
    builder, reference = _codec(native, CONFUCIUS, {}, False)
    req = _request(tokens, seed)
    packet = builder.build(row, req, True, 0)
    if len(tokens) == 1518:
        assert "1518-token semantic budget" in caplog.text
    if not packet["semantic_codes"].numel():
        assert "generated no semantic codes" in caplog.text
        assert "style" not in packet
    else:
        assert packet["condition_vector"].data_ptr() != metadata["condition_vector"].data_ptr()
    _equal(packet, reference(None, row, req))


@pytest.mark.parametrize("key", PROFILES)
def test_conditioning_and_policy_flags_are_mandatory(native, key):
    builder, reference = _codec(native, key, {}, False)
    req = _request([5, 8193])
    for name in _meta(key, False):
        if name == "duration_factor":
            continue
        row = {f"meta.{k}": v for k, v in _meta(key, False).items() if k != name}
        with pytest.raises(ValueError, match=name):
            reference(None, row, req)
        with pytest.raises(ValueError, match=name):
            builder.build(row, req, True, 0)
    for source in ([], [8193]) if key in INDEX else ([],):
        request = _request(source)
        row = {"meta": _meta(key, False)}
        with pytest.raises(ValueError):
            reference(None, row, request)
        with pytest.raises(ValueError):
            builder.build(row, request, True, 0)


@pytest.mark.parametrize("key", INDEX)
@pytest.mark.parametrize("shape", [None, (0, 3), (1, 3), (3, 3)])
def test_index_malformed_latent_is_rejected_before_slicing(native, key, shape):
    row = {"meta": _meta(key), "codes.mel": torch.tensor([[4], [8193]])}
    if shape is not None:
        row["hidden_states.latent"] = torch.zeros(shape)
    builder, reference = _codec(native, key, {}, False)
    req = _request([])
    with pytest.raises(ValueError):
        reference(None, row, req)
    with pytest.raises(ValueError, match="latent"):
        builder.build(row, req, True, 0)


@pytest.mark.parametrize("key", PROFILES)
def test_engine_placeholder_requires_finished_and_skips_cancelled_index(native, key):
    path = _select_processor_funcs(resolve_pipeline_config(key).stages[1], False)[0]
    parents = [SimpleNamespace(finished=False), SimpleNamespace(finished=True)]
    parents.extend(
        SimpleNamespace(finished=True, status=SimpleNamespace(name=name))
        for name in ("ABORTED", "IGNORED", "ERROR", "CANCEL")
    )
    parents.append(SimpleNamespace(finished=True, aborted=True))
    assert native.InputPolicy(path).transform(parents) == _hook(path)(parents)
    if key in INDEX:
        for parent in parents[2:]:
            assert _compare(native, key, None, parent) is None


@pytest.mark.parametrize(
    "key,use_latent", [(CONFUCIUS, False), *((key, enabled) for key in INDEX for enabled in (False, True))]
)
@pytest.mark.parametrize("atomic", [False, True])
def test_real_decode_accumulation_replacement_and_client_visibility(native, key, use_latent, atomic, monkeypatch):
    scope = uuid.uuid4().hex
    cfg = [_configuration(key, stage, False, {}, scope=scope, atomic=atomic) for stage in (0, 1)]
    profile = resolve_pipeline_config(key)
    native.check_topology(
        [
            native.StageRoute(
                i,
                config.model_config.model_stage,
                config.model_config.worker_type,
                False,
                config.model_config.custom_process_next_stage_input_func,
            )
            for i, config in enumerate(cfg)
        ],
        [list(stage.input_sources) for stage in profile.stages],
        [_select_processor_funcs(stage, False)[0] for stage in profile.stages],
    )
    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_TRIPWIRES", "1")
    with ExitStack() as stack:
        tx, rx = (_plane(config, stack) for config in cfg)
        rx.register_receivers([OmniChunkRecvHandle("r", "s")])
        tx.register_request(_request([], 88))
        for i, token in enumerate([3, 4, 8193]):
            if key == CONFUCIUS:
                row = {"meta": _meta(key)} if not i else {"meta.semantic_code_count": i}
            else:
                row = {"meta": _meta(key, use_latent, i + 1)}
                if use_latent:
                    row.update(
                        {"codes.mel": torch.tensor([[token]]), "hidden_states.latent": torch.full((1, 4), float(token))}
                    )
            client = [{"text": torch.tensor([token])}]
            output = _output([row], tokens=[[token]], multimodal_outputs=client)
            if i == 1:
                output.pooler_output = [torch.tensor([45])]
            tx.reserve_output(output)
            tx.publish_output(output)
            if i == 1:
                assert output.pooler_output[0].item() == 45
            else:
                assert output.pooler_output is None
            if key in INDEX and i != 1:
                assert output.multimodal_outputs is None
            else:
                assert output.multimodal_outputs is client
        tx.request_terminal({"r"})
        tx.drain_outputs()
        assert not tx.get_omni_connector_output().permanent_send_failures
        assert tx.coverage()["execution"]["policy"]["emitted"] == 1
        _until(lambda: rx.coverage()["endpoint"]["received"] == 1)
        packet = rx.recv_full_payload_inputs(None)["r"]
        signals = rx.get_omni_connector_output()
        assert signals.stage_recv_req_ids == {"r"} and not signals.permanent_recv_failures
        assert packet["seed"] == 88 and packet["meta"]["finished"]
        if key == CONFUCIUS:
            assert packet["semantic_codes"].tolist() == [3, 4]
            assert packet["condition_vector"].shape == (1, 3)
        else:
            assert packet["mel_codes"].tolist() == [[3, 4]]
            assert packet["code_lens"].tolist() == [2]
            assert packet["S_ref"].shape == (1, 3, 2) and packet["S_ref"].unique().item() == 3
            assert packet["duration_factor"] == 1.5
            if use_latent:
                assert packet["latent"][0, :, 0].tolist() == [3, 4]
            else:
                assert "latent" not in packet
        for plane in (tx, rx):
            assert not any(plane.coverage()["tripwires"]["counts"].values())
        rx.abort_requests({"r"})


@pytest.mark.parametrize("key", PROFILES)
def test_malformed_full_output_is_request_local(native, key):
    scope = uuid.uuid4().hex
    with ExitStack() as stack:
        peer = native.ShmBackend(scope, 1, True)
        stack.callback(peer.close)
        tx = _plane(_configuration(key, 0, False, {}, scope=scope), stack)
        first, second = _request([]), _request([])
        second.req_id, second.external_req_id = "good", "good"
        tx.register_request(first)
        tx.register_request(second)
        output = _output([{}, {"meta": _meta(key, False)}], ids=["r", "good"], tokens=[[7], [8]])
        tx.reserve_output(output)
        tx.publish_output(output)
        tx.request_terminal({"r", "good"})
        tx.drain_outputs()
        assert set(tx.get_omni_connector_output().permanent_send_failures) == {"r"}
        assert peer.claim("s_0_0")[0] == "miss"
        status, data, error = peer.claim("good_0_0")
        assert status == "claimed", error
        packet = native.decode_payload(data)
        assert packet["seed"] == 123
        assert tx.coverage()["execution"]["policy"]["request_errors"] == 1

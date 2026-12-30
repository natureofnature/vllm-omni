# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Transfer channels after host copies and before native publication."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tests.worker import test_omni_ar_model_runner as ar
from tests.worker import test_rust_producer as producer
from vllm_omni.worker import omni_ar_model_runner as runner

two_request_ar_runner = ar.two_request_ar_runner
start = producer.start
pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture
def native(monkeypatch):
    monkeypatch.setattr(torch.accelerator, "set_stream", lambda stream: None)
    return pytest.importorskip("_omni_shm")


def _trap_python_tx(monkeypatch):
    def blocked(*args, **kwargs):
        pytest.fail("rust_full sender reached Python transfer processing")

    for name in ("_route_transfer_rows", "_full_payload_token_ranges", "_clear_failed_transfer_row"):
        monkeypatch.setattr(runner.OmniAsyncOutput, name, blocked)


def _batch():
    return SimpleNamespace(
        num_reqs=2,
        query_start_loc_np=np.array([0, 4, 8]),
        num_scheduled_tokens=np.array([4, 4]),
        num_computed_tokens_np=np.array([10, 20]),
        num_tokens_after_padding=8,
    )


@pytest.mark.parametrize("streaming,bridge", [(False, False), (True, False), (True, True)])
def test_speculative_rows_masked_before_kv_and_publication(monkeypatch, native, streaming, bridge):
    def collect(extension):
        order = []

        def kv(output):
            assert output.sampled_token_ids == [[1, 2, 3], []]
            assert output.request_errors == {"b": "bad"}
            assert output.multimodal_outputs[1] == {}
            assert output.inter_stage_outputs[1] is None
            order.append("kv")

        def publish(output):
            order.append("publish")
            return output

        counts = torch.tensor([3, 1])
        rejected = torch.tensor([1, 3])
        sampled = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
        output = ar._async_output(
            req_ids=["a", "b"],
            input_batch=_batch(),
            sampler_output=ar.SamplerOutput(sampled, None, None, counts, rejected),
            num_sampled_tokens=counts,
            num_rejected_tokens=rejected,
            text_hidden=torch.arange(16).reshape(8, 2),
            multimodal_outputs={"latent_input_ids": torch.arange(8).reshape(8, 1)},
            hidden_state_slices={"a": torch.tensor([42])},
            engine_output_type="latent",
            async_chunk=streaming,
            partition_async_payload=streaming and not bridge,
            request_errors=(torch.tensor([False, True]), "bad"),
            take_kv_transfer_results=kv,
            finalize_output=publish,
            native_snapshots=extension,
            tx_sender=extension is not None,
        ).get_output()
        assert order == ["kv", "publish"]
        if streaming and not bridge:
            assert output.pooler_output is None
        else:
            assert output.pooler_output is output.inter_stage_outputs
        assert output.full_payload_token_ranges == (None if streaming else {"a": (10, 13), "b": (20, 21)})
        return output

    before = native.tx_output_counts()
    expected = collect(None)
    assert native.tx_output_counts() == before
    _trap_python_tx(monkeypatch)
    actual = collect(native)
    torch.testing.assert_close(actual.inter_stage_outputs, expected.inter_stage_outputs)
    torch.testing.assert_close(actual.multimodal_outputs, expected.multimodal_outputs)
    delta = {k: v - before[k] for k, v in native.tx_output_counts().items()}
    assert delta == dict(calls=1, rows=2, ranges=0 if streaming else 2, masked=1, errors=0)


@pytest.mark.parametrize("mode", ["thinker", "talker", "full", "deferred"])
def test_qwen_sample_tokens_selects_sender_native_boundary(two_request_ar_runner, monkeypatch, native, mode):
    _trap_python_tx(monkeypatch)
    before = native.tx_output_counts()
    ar._exercise_native_qwen_snapshot(two_request_ar_runner, monkeypatch, mode, gpu=False)
    after = native.tx_output_counts()
    assert after["calls"] == before["calls"] + 1
    assert after["rows"] == before["rows"] + 2
    assert after["ranges"] == before["ranges"] + (2 if mode in ("full", "deferred") else 0)


def test_hidden_opt_in_is_client_only_even_during_publication(start, native, monkeypatch):
    _trap_python_tx(monkeypatch)
    stage = start()
    stage.sender.register_request(producer._request())
    frame = producer._frame(2)
    output = ar._async_output(
        req_ids=["r"],
        input_batch=SimpleNamespace(num_reqs=1, query_start_loc_np=np.array([0, 1]), num_scheduled_tokens=[1]),
        async_chunk=True,
        multimodal_outputs={"codes": {"audio": frame["codes.audio"]}},
        finalize_multimodal=lambda snapshot, counts: runner.RequestOutputSnapshot([frame]),
        hidden_state_slices={"r": torch.tensor([42])},
        native_snapshots=native,
        tx_sender=True,
    ).get_output()
    assert output.inter_stage_outputs[0] is frame
    assert "teacher_hidden_states" not in frame
    assert output.multimodal_outputs[0]["teacher_hidden_states"].tolist() == [42]

    class ClientReadTrap:
        def __getattr__(self, name):
            if name == "multimodal_outputs":
                pytest.fail("native publisher read a client-only field")
            return getattr(output, name)

    producer._publish(stage.sender, ClientReadTrap())
    stage.sender.request_terminal({"r"})
    stage.sender.drain_outputs()
    assert stage.claim(0)["codes"]["audio"].tolist()[0] == 2
    assert stage.claim(1)["meta"]["finished"]


def test_model_partitioned_rows_accept_unspecified_output_type(native, monkeypatch):
    # An already-partitioned snapshot bypasses the generic output_type: str API.
    def collect(extension):
        rows = [{"codes.audio": torch.tensor([[2, 12]])}]
        output = ar._async_output(
            input_batch=SimpleNamespace(num_reqs=1, query_start_loc_np=np.array([0, 1]), num_scheduled_tokens=[1]),
            engine_output_type=None,
            async_chunk=True,
            partition_async_payload=False,
            multimodal_outputs={"codes": {"audio": rows[0]["codes.audio"]}},
            finalize_multimodal=lambda snapshot, counts: runner.RequestOutputSnapshot(rows),
            native_snapshots=extension,
            tx_sender=extension is not None,
        ).get_output()
        assert output.pooler_output is output.inter_stage_outputs is rows
        return output.inter_stage_outputs, output.multimodal_outputs, output.full_payload_token_ranges

    expected = collect(None)
    _trap_python_tx(monkeypatch)
    before = native.tx_output_counts()
    torch.testing.assert_close(collect(native), expected)
    after = native.tx_output_counts()
    assert after["calls"] == before["calls"] + 1
    assert after["errors"] == before["errors"]


@pytest.mark.parametrize("pcm", [False, True])
def test_text_restriction_and_streaming_pcm_preserve_only_client_fields(native, monkeypatch, pcm):
    _trap_python_tx(monkeypatch)
    keep = torch.tensor([8])
    audio = SimpleNamespace(to_cpu=lambda *args: SimpleNamespace(get_output=lambda: [{"model_outputs": keep}]))
    output = ar._async_output(
        input_batch=SimpleNamespace(num_reqs=1, query_start_loc_np=np.array([0, 1]), num_scheduled_tokens=[1]),
        engine_output_type="audio" if pcm else "text",
        streaming_audio=audio if pcm else None,
        client_output_keys=("model_outputs",),
        async_chunk=True,
        multimodal_outputs={"latent": torch.tensor([3])},
        finalize_multimodal=None
        if pcm
        else lambda snapshot, counts: runner.RequestOutputSnapshot(
            [{"latent": keep}], [{"model_outputs": keep, "other": keep}]
        ),
        native_snapshots=native,
        tx_sender=True,
    ).get_output()
    assert output.pooler_output is output.inter_stage_outputs is output.full_payload_token_ranges is None
    torch.testing.assert_close(output.multimodal_outputs, [{"model_outputs": keep}])


def test_empty_rows_range_edges_and_prevalidation(native):
    output = SimpleNamespace(req_ids=["a", "b"])

    def install(rows, starts, counts):
        return native.tx_channels(output, rows, "latent", False, output.req_ids, starts, counts, full=True, num_reqs=2)

    assert install([], None, [1, 2]) is None
    assert output.inter_stage_outputs is output.pooler_output is output.full_payload_token_ranges is None
    assert install(None, [4, 8], None) is None
    assert output.full_payload_token_ranges is None
    rows = [{"first": 1}, {"second": 2}]
    assert install(rows, [4, 8], [-1, 2]) is rows
    assert output.full_payload_token_ranges == {"a": (4, 4), "b": (8, 10)}

    errors = native.tx_output_counts()["errors"]
    with pytest.raises(ValueError, match="transfer row count"):
        install([None], [0, 0], [1, 2])
    with pytest.raises(OverflowError):
        install([None, None], [0, 2**63 - 1], [1, 2])
    assert output.pooler_output is output.inter_stage_outputs is rows
    assert output.full_payload_token_ranges == {"a": (4, 4), "b": (8, 10)}
    output.inter_stage_outputs = [None]
    with pytest.raises(ValueError, match="transfer rows"):
        native.tx_mask(output, [True, False])
    assert rows[0] == {"first": 1}
    assert native.tx_output_counts()["errors"] == errors + 3


def test_sender_requires_exact_tx_extension_before_materialization(native, monkeypatch):
    plane = SimpleNamespace(backend="rust_full", _can_send=True)
    monkeypatch.setattr(runner.OmniGPUModelRunner, "__init__", lambda self: setattr(self, "_omni_data_plane", plane))
    monkeypatch.setattr(runner, "_snapshot_backend", lambda _: native)
    runner.OmniARModelRunner()
    for key in ("TX_OUTPUT_API_VERSION", "tx_channels", "tx_counts", "tx_mask", "tx_output_counts"):
        with monkeypatch.context() as patch:
            patch.setattr(native, key, True if key == "TX_OUTPUT_API_VERSION" else None)
            with pytest.raises(RuntimeError, match="TX output ABI"):
                runner.OmniARModelRunner()
    with pytest.raises(RuntimeError, match="requires native TX snapshots"):
        ar._async_output(tx_sender=True)
    monkeypatch.setattr(runner, "_snapshot_backend", lambda _: pytest.fail("unexpected TX check"))
    for plane.backend, plane._can_send in (("python", True), ("rust", True), ("rust_full", False)):
        runner.OmniARModelRunner()

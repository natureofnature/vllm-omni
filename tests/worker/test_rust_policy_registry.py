# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Discovery and validation against installed, fully resolved stage processors."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from benchmarks.distributed.omni_connectors.policy_manifest import hook_inventory, manifest
from vllm_omni.engine.stage_init_utils import _resolve_prewarm_payload_hook
from vllm_omni.worker.rust_full import TOKEN_ONLY

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
MODULE = "vllm_omni.model_executor.stage_input_processors.qwen3_omni."


def test_registered_connector_hooks_are_classified():
    expected = Path(__file__).with_name("fixtures").joinpath("connector_policy_hooks.txt")
    rows = [line.split() for line in expected.read_text(encoding="utf-8").splitlines()]
    assert hook_inventory() == {path: kind for kind, path in rows}


@pytest.fixture
def native():
    return pytest.importorskip("_omni_shm")


def test_manifest_reports_supported_paths_without_claiming_unsupported_edges(native):
    from vllm_omni.config.pipeline_registry import OMNI_PIPELINES

    profiles = {(row["key"], row["mode"]): row for row in manifest(native)}
    assert len(profiles) == 2 * len(OMNI_PIPELINES)
    for mode in ("stream", "full"):
        row = profiles["qwen3_omni_moe", mode]
        assert row["topology"] == "compiled"
        assert row["stages"][0]["hooks"]["builder"]["status"] == "native"
        assert row["stages"][1]["hooks"]["builder"]["status"] == "native"
        assert profiles["qwen3_omni_moe_thinker_only", mode]["topology"] == "single_stage"
    assert set(native.policy_hooks()) <= hook_inventory().keys()


def test_native_graph_checks_complete_chain_and_exact_hooks(native):
    route = native.StageRoute
    head = route(0, "thinker", "ar", False, MODULE + "thinker2talker_full_payload")
    middle = route(1, "talker", "ar", False, MODULE + "talker2code2wav_full_payload")
    tail = route(2, "code2wav", "generation", False, None)
    assert head.inbound is tail.outbound is None
    assert head.outbound == middle.inbound == (0, 1)
    assert middle.outbound == tail.inbound == (1, 2)
    assert tail.owners()["snapshot"] == "none"
    assert tail.owners()["aggregate"] == "rust"
    sources = [[], [0], [1]]
    inputs = [None, TOKEN_ONLY, None]
    native.check_topology([head, middle, tail], sources, inputs)
    changed = route(2, "code2wav", "generation", True, None)
    for chain, upstream, hooks in (
        ([head, middle, tail], [[], [0], [0]], inputs),
        ([head, middle, tail], [[], [0], [0, 1]], inputs),
        ([head, middle, tail], sources, [None, None, None]),
        ([head, middle, tail], sources, [None, "unknown.thinker2talker_token_only", None]),
        ([head, middle], sources[:2], inputs[:2]),
        ([head, tail, middle], sources, inputs),
        ([head, middle, changed], sources, inputs),
        ([head], [[]], [None]),
    ):
        with pytest.raises(ValueError):
            native.check_topology(chain, upstream, hooks)
    for bad in (
        (0, "thinker", "ar", True, head.processor),
        (0, "thinker", "ar", False, "other.thinker2talker_full_payload"),
        (0, "thinker", "ar", False, TOKEN_ONLY),
        (0, "talker", "ar", False, head.processor),
        (1, "talker", "generation", False, middle.processor),
        (1, "talker", "ar", True, None),
    ):
        with pytest.raises(ValueError, match="processor|producer"):
            route(*bad)


def test_registry_never_imports_unknown_connector_hooks(native, monkeypatch):
    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", "rust_full")
    with pytest.raises(ValueError, match="prewarm payload"):
        _resolve_prewarm_payload_hook("unknown.module.callback")
    with pytest.raises(ValueError, match="input processor"):
        native.InputPolicy("unknown.module.thinker2talker_token_only")


def test_compiled_policy_counts_buffering_and_isolates_stream_lifecycle(native):
    fqn = MODULE + "talker2code2wav_async_chunk"
    model = SimpleNamespace(model_stage="talker", worker_type="ar", stage_id=1, async_chunk=True)
    policy = native.StagePolicy(fqn, None, model, {"codec_chunk_frames": 2})
    assert policy.processor == fqn

    def step(stream, token):
        request = SimpleNamespace(external_req_id=stream)
        return policy.build({"codes": {"audio": torch.tensor([[token, 9]])}}, request, False, 0)

    assert step("a", 1) is None
    assert step("b", 2) is None
    policy.clear("a")
    assert step("a", 3) is None
    assert step("b", 4)["codes"]["audio"].tolist() == [2, 4, 9, 9]
    assert policy.stats() == {
        "emitted": 1,
        "buffered": 3,
        "built": 4,
        "build_errors": 0,
        "defer_errors": 0,
        "deferred_frames": 0,
        "placeholder_frames": 0,
        "skipped_references": 0,
        "rejected_audio": 0,
    }

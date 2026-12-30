# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Discovery and validation against installed, fully resolved stage processors."""

from collections import Counter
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
    assert profiles["bagel", "full"]["selection"] == "physical"
    assert profiles["bagel", "stream"]["selection"] == "coerced"
    for mode in ("full", "stream"):
        collector = profiles["bagel", mode]["stages"][1]["hooks"]["cfg_kv_collect_func"]
        assert collector["registered_as"] == "cfg_kv_collect_func"
        assert collector["selected"] is (mode == "full")
    assert profiles["wan2_2_egd", "full"]["selection"] == "not_checked"
    assert profiles["ming_flash_omni", "full"]["selection"] == "engine_only"
    assert profiles["miso_tts", "full"]["selection"] == "unsupported"
    assert profiles["miso_tts", "stream"]["selection"] == "physical"
    assert not profiles["arktts", "full"].get("edges")
    for row in profiles.values():
        accepted = row["selection"] in {"physical", "engine_only"}
        if accepted:
            workers = {e["source"] for e in row["edges"] if e["kind"] == "worker"}
            for edge in row["edges"]:
                hooks = row["stages"][edge["target"]]["hooks"]
                if edge["kind"] == "engine":
                    assert hooks["input"]["selected"]
                if edge["kind"] == "kv":
                    assert edge["prompt_hook"] == hooks.get("input", {}).get("path")
            for s in row["stages"]:
                if "builder" in s["hooks"]:
                    assert s["stage"] in workers
        for stage in row["stages"]:
            for hook in stage["hooks"].values():
                assert hook["selected"] == (accepted and hook["status"] == "native")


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


def test_diagnostic_inventory_does_not_register_a_kv_collector_as_an_input(native):
    hooks = native.policy_hooks()
    inputs = native.input_policy_counts()
    engines = native.engine_edge_counts()
    inventory = native.connector_hook_inventory()
    assert inventory.keys() == {path for path, kind in hook_inventory().items() if kind == "connector"}
    assert Counter(inventory.values()) == {
        "stream": 29,
        "full": 19,
        "input": 48,
        "async_chunk_prewarm_payload_func": 1,
        "cfg_kv_collect_func": 1,
    }
    (collector,) = inventory.keys() - hooks.keys()
    assert inventory.pop(collector) == "cfg_kv_collect_func"
    assert inventory == hooks
    assert collector not in engines and collector not in inputs
    assert inputs.keys() == {path for path, kind in hooks.items() if kind == "input"}
    assert native.connector_hook_inventory()[collector] == "cfg_kv_collect_func"
    assert native.policy_hooks() == hooks
    assert native.input_policy_counts() == inputs
    assert native.engine_edge_counts() == engines


def _resolved(key, streaming=False):
    from vllm_omni.config.omni_config import VllmOmniConfig
    from vllm_omni.config.pipeline_registry import resolve_pipeline_config

    pipeline = resolve_pipeline_config(key)
    config = VllmOmniConfig.from_pipeline_config(pipeline, cli_overrides={"async_chunk": streaming})
    return [config.stage_by_id(s.stage_id) for s in pipeline.stages]


def test_typed_manifest_guards(native, monkeypatch):
    from benchmarks.distributed.omni_connectors.policy_manifest import _select

    stages = _resolved("bagel")
    expected = {"selection": "physical", "edges": [{"source": 0, "target": 1, "kind": "kv", "prompt_hook": None}]}
    assert _select(stages, False, native) == expected
    assert _select(stages, True, native)["selection"] == "coerced"
    for i, key in ((0, "need_send_cache"), (1, "need_recv_cache"), (0, "per_sample_kv")):
        kv = stages[i].connector_config.omni_kv_config
        with monkeypatch.context() as patch:
            patch.setitem(kv, key, not kv.get(key))
            assert _select(stages, False, native)["selection"] == "unsupported"
    for obj, field, value in (
        (stages[0].model_config, "session_mode", "duplex"),
        (stages[1].stage_pipeline_config, "cfg_kv_collect_func", "unregistered.collector"),
        (stages[0].stage_pipeline_config, "model_stage", "other"),
    ):
        with monkeypatch.context() as patch:
            patch.setitem(vars(obj), field, value)
            assert _select(stages, False, native)["selection"] == "unsupported"
    with monkeypatch.context() as patch:
        patch.setattr(stages[0].connector_config, "omni_kv_config", None)
        assert _select(stages, False, native)["selection"] == "not_checked"
    assert _select(stages, False, native) == expected


def test_manifest_prewarm_and_sessions(native, monkeypatch):
    from benchmarks.distributed.omni_connectors.policy_manifest import _select

    for streaming in (False, True):
        stages = _resolved("minicpmo_4_5", streaming)
        assert _select(stages, streaming, native)["edges"] == [
            {"source": 0, "target": 1, "kind": "engine"},
            {"source": 1, "target": 2, "kind": "worker"},
        ]
        for path in (None, "unregistered.prewarm"):
            with monkeypatch.context() as patch:
                patch.setitem(vars(stages[-1].stage_pipeline_config), "async_chunk_prewarm_payload_func", path)
                assert _select(stages, streaming, native)["selection"] == "unsupported"


def test_manifest_source_requires_consistent_release_build(monkeypatch, tmp_path):
    import json

    from benchmarks.distributed.omni_connectors import policy_manifest as report
    from benchmarks.distributed.omni_connectors.qwen3_campaign import MANIFEST, sha

    root = tmp_path
    monkeypatch.setattr(report, "__file__", str(root / "benchmarks/distributed/omni_connectors/policy_manifest.py"))
    (root / "rust").mkdir()
    for name, text in {"REV": "a" * 40, "TREE": "b" * 40, "rust/Cargo.toml": "", "rust/Cargo.lock": ""}.items():
        (root / name).write_text(text, encoding="utf-8")
    binary = root / "_omni_shm.so"
    binary.write_bytes(b"test")
    module = SimpleNamespace(__file__=str(binary))
    source = report._source(module, require_build=False)
    assert source["extension_sha256"] == sha(binary)
    assert not source["build_verified"]
    with pytest.raises(ValueError, match="native release build"):
        report._source(module, require_build=True)
    keys = ("revision", "tree", "rust_sha256", "lock_sha256", "extension_sha256")
    build = {k: source[k] for k in keys}
    build.update(profile="release", cargo="cargo", rustc="rustc")

    def write(data):
        (root / MANIFEST).write_text(json.dumps(data, sort_keys=True) + "\n", encoding="utf-8")

    write(build)
    assert report._source(module, require_build=True)["build_verified"]
    for key in keys:
        write({**build, key: "c" * len(build[key])})
        with pytest.raises(ValueError, match="native release build"):
            report._source(module, require_build=False)


def test_registered_input_on_wrong_edge_and_wrong_engine_media_contract(native, monkeypatch):
    from benchmarks.distributed.omni_connectors.policy_manifest import _select
    from vllm_omni.config.omni_config import VllmOmniConfig
    from vllm_omni.model_executor.models.qwen3_omni.pipeline import QWEN3_OMNI_PIPELINE

    cfg = VllmOmniConfig.from_pipeline_config(QWEN3_OMNI_PIPELINE, cli_overrides={"async_chunk": False})
    stages = [cfg.stage_by_id(i) for i in range(3)]
    assert _select(stages, False, native)["selection"] == "physical"
    wrong = _resolved("ming_flash_omni")[1].custom_process_input_func
    assert native.connector_hook_inventory()[wrong] == "input"
    monkeypatch.setattr(stages[1], "_resolved_custom_process_input_func", wrong)
    assert _select(stages, False, native)["selection"] == "unsupported"

    engine = _resolved("ming_flash_omni")
    assert _select(engine, False, native)["selection"] == "engine_only"
    target = engine[1]
    monkeypatch.setitem(
        vars(target.stage_pipeline_config), "requires_multimodal_data", not target.requires_multimodal_data
    )
    assert _select(engine, False, native)["selection"] == "unsupported"

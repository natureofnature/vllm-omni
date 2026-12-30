# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from contextlib import ExitStack
from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from tests.helpers.stage_config import get_deploy_config_path

# Use the new import path for initialization utilities
from vllm_omni.distributed.omni_connectors.utils.config import (
    stage_receives_chunks,
    stage_sends_async_output,
)
from vllm_omni.distributed.omni_connectors.utils.initialization import (
    load_omni_transfer_config,
    resolve_omni_kv_config_for_stage,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize(
    ("backend", "sender", "receiver"),
    [
        ("python", "rust", "python"),
        ("python", "python", "rust"),
        ("python", "rust", "typo"),
        ("python", "python", None),
        ("rust_full", "rust", "python"),
        ("rust_full", "python", "python"),
    ],
)
@pytest.mark.parametrize("legacy", [False, True])
def test_model_transfer_loader_never_drops_native_configuration(
    tmp_path, monkeypatch, legacy, backend, sender, receiver
):
    from vllm_omni.engine.stage_init_utils import load_omni_transfer_config_for_model

    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", backend)

    def decl(implementation):
        return {"name": "SharedMemoryConnector", "extra": {"implementation": implementation}}

    connectors = {"out": decl(sender)}
    stages = [
        {"stage_id": 0, "output_connectors": {"to_stage_1": "out"}},
        {"stage_id": 1, "input_connectors": {"from_stage_0": decl(receiver)}},
    ]
    config = (
        {"runtime": {"connectors": connectors}, "stage_args": stages}
        if legacy
        else {"connectors": connectors, "stages": stages}
    )
    deploy = tmp_path / "deploy.yaml"
    deploy.write_text(yaml.safe_dump(config))
    # The first valid Rust sender needs the native validator before the
    # opposite declaration is parsed. A missing extension must never fall back.
    if (backend, sender, receiver) == ("rust_full", "rust", "python") and find_spec("_omni_shm") is None:
        with pytest.raises(ModuleNotFoundError) as exc:
            load_omni_transfer_config_for_model("demo", str(deploy), deployment_scope="launch")
        assert exc.value.name == "_omni_shm"
        return
    with pytest.raises(ValueError, match="implementation"):
        load_omni_transfer_config_for_model("demo", str(deploy), deployment_scope="launch")


def test_model_transfer_loader_uses_effective_base_and_platform_on_both_hosts(tmp_path, monkeypatch):
    from vllm_omni.engine.stage_init_utils import get_stage_connector_spec, load_omni_transfer_config_for_model
    from vllm_omni.platforms import current_omni_platform

    monkeypatch.delenv("VLLM_OMNI_CONNECTOR_BACKEND", raising=False)
    base = {
        "connectors": {
            name: {"name": "SharedMemoryConnector", "extra": {"implementation": "rust"}} for name in ("tx", "rx")
        },
        "stages": [
            {"stage_id": 0, "output_connectors": {"to_stage_1": "tx"}},
            {"stage_id": 1, "input_connectors": {"from_stage_0": "rx"}},
        ],
    }
    (tmp_path / "base.yaml").write_text(yaml.safe_dump(base))
    deploy = tmp_path / "overlay.yaml"
    overlay = {
        "base_config": "base.yaml",
        "platforms": {"cuda": {"connectors": {"rx": {"extra": {"implementation": "python"}}}}},
    }
    deploy.write_text(yaml.safe_dump(overlay))
    monkeypatch.setattr(current_omni_platform, "device_name", "cpu")
    for stage, role in enumerate(("sender", "receiver")):
        config = load_omni_transfer_config_for_model("demo", str(deploy), deployment_scope="headless-id")
        extra = get_stage_connector_spec(config, stage, async_chunk=True)["extra"]
        assert (extra["role"], extra["wakeup_scope"], extra["implementation"]) == (role, "headless-id", "rust")
    monkeypatch.setattr(current_omni_platform, "device_name", "cuda")
    with pytest.raises(ValueError, match="Conflicting connector implementations"):
        load_omni_transfer_config_for_model("demo", str(deploy), deployment_scope="headless-id")


def test_model_transfer_loader_preserves_python_fallback_only(tmp_path, monkeypatch):
    from vllm_omni.engine.stage_init_utils import load_omni_transfer_config_for_model

    deploy = tmp_path / "deploy.yaml"
    deploy.write_text(yaml.safe_dump({"stages": [{"stage_id": 0, "output_connectors": {"to_stage_1": "absent"}}]}))
    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", "python")
    assert load_omni_transfer_config_for_model("demo", None) is None
    assert load_omni_transfer_config_for_model("demo", str(deploy)) is None
    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", "rust_full")
    with pytest.raises(ValueError, match="requires a deployment"):
        load_omni_transfer_config_for_model("demo", None)
    with pytest.raises(ValueError, match="Undefined connector"):
        load_omni_transfer_config_for_model("demo", str(deploy))


@pytest.mark.parametrize(
    "text",
    [
        "connectors: null\nstages: [{stage_id: 0, output_connectors: {to_stage_1: absent}}]",
        "runtime: null\nstage_args: [{stage_id: 0}]",
        "stages: null",
        "stage_args: null",
        "stages: [null, 7]",
        "stages: [{stage_id: 0, output_connectors: [absent]}]",
        "stages: [{stage_id: 0, input_connectors: null}]",
        "connectors: []\nstages: [{stage_id: 0, output_connectors: {to_stage_1: absent}}]",
    ],
)
def test_model_transfer_loader_malformed_python_yaml_keeps_original_fallback(tmp_path, monkeypatch, text):
    from vllm_omni.engine.stage_init_utils import load_omni_transfer_config_for_model

    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", "python")
    deploy = tmp_path / "deploy.yaml"
    deploy.write_text(text)
    assert load_omni_transfer_config_for_model("demo", str(deploy)) is None


@pytest.mark.parametrize("choice", ["python", "rust", "typo", None])
def test_model_transfer_loader_missing_base_respects_explicit_overlay(tmp_path, monkeypatch, choice):
    from vllm_omni.engine.stage_init_utils import load_omni_transfer_config_for_model

    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", "python")
    deploy = tmp_path / "overlay.yaml"
    deploy.write_text(
        yaml.safe_dump({"base_config": "missing.yaml", "connectors": {"x": {"extra": {"implementation": choice}}}})
    )
    if choice == "python":
        assert load_omni_transfer_config_for_model("demo", str(deploy)) is None
    else:
        with pytest.raises(FileNotFoundError):
            load_omni_transfer_config_for_model("demo", str(deploy))


@pytest.mark.parametrize("malformed", [None, 8, []])
def test_model_transfer_loader_bad_stage_cannot_hide_active_native_edge(tmp_path, monkeypatch, malformed):
    from vllm_omni.engine.stage_init_utils import load_omni_transfer_config_for_model

    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", "python")
    deploy = tmp_path / "deploy.yaml"
    connector = {"name": "SharedMemoryConnector", "extra": {"implementation": "rust"}}
    raw = {"stages": [malformed, {"stage_id": 1, "input_connectors": {"from_stage_0": connector}}]}
    deploy.write_text(yaml.safe_dump(raw))
    with pytest.raises(TypeError) as original:
        load_omni_transfer_config(config_dict=raw)
    with pytest.raises(TypeError) as outer:
        load_omni_transfer_config_for_model("demo", str(deploy))
    assert str(outer.value) == str(original.value)


@pytest.mark.parametrize("choice", ["python", "rust"])
@pytest.mark.parametrize("bad", ["2026-99-99", "!!int invalid", "!!bool perhaps", "[broken"])
def test_model_transfer_loader_failed_yaml_preserves_original_error_or_python_fallback(
    tmp_path, monkeypatch, choice, bad
):
    from vllm_omni.config.stage_config import resolve_deploy_yaml
    from vllm_omni.engine.stage_init_utils import load_omni_transfer_config_for_model

    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", "python")
    deploy = tmp_path / "overlay.yaml"
    deploy.write_text(
        f"base_config: missing.yaml\nconnectors:\n  edge:\n    extra:\n      implementation: {choice}\nnote: {bad}\n"
    )
    if choice == "python":
        assert load_omni_transfer_config_for_model("demo", str(deploy)) is None
    else:
        with pytest.raises((ValueError, KeyError, FileNotFoundError, yaml.YAMLError)) as original:
            resolve_deploy_yaml(deploy)
        with pytest.raises(type(original.value)) as outer:
            load_omni_transfer_config_for_model("demo", str(deploy))
        assert str(outer.value) == str(original.value)


def test_model_transfer_loader_missing_nested_base_checks_readable_intermediate(tmp_path, monkeypatch):
    from vllm_omni.engine.stage_init_utils import load_omni_transfer_config_for_model

    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", "python")
    deploy = tmp_path / "deploy.yaml"
    deploy.write_text("base_config: intermediate.yaml\n")
    (tmp_path / "intermediate.yaml").write_text(
        "base_config: missing.yaml\nconnectors: {x: {extra: {implementation: rust}}}\n"
    )
    with pytest.raises(FileNotFoundError):
        load_omni_transfer_config_for_model("demo", str(deploy))


@pytest.mark.parametrize("choice", ["python", "rust"])
@pytest.mark.parametrize("declaration", ["extra: {<<: *options}", "<<: *connector"])
def test_model_transfer_loader_unresolved_overlay_honors_yaml_merges(tmp_path, monkeypatch, choice, declaration):
    from vllm_omni.engine.stage_init_utils import load_omni_transfer_config_for_model

    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", "python")
    deploy = tmp_path / "deploy.yaml"
    deploy.write_text(
        "base_config: missing.yaml\n"
        f"x-options: &options {{implementation: {choice}}}\n"
        "x-connector: &connector {name: SharedMemoryConnector, extra: *options}\n"
        f"connectors:\n  edge:\n    {declaration}\n"
    )
    if choice == "python":
        assert load_omni_transfer_config_for_model("demo", str(deploy)) is None
    else:
        with pytest.raises(FileNotFoundError):
            load_omni_transfer_config_for_model("demo", str(deploy))


@pytest.mark.parametrize("choice", ["python", "rust"])
@pytest.mark.parametrize("extra", ['"${opts}"', '{implementation: "${opts.implementation}"}'])
def test_model_transfer_loader_unresolved_overlay_resolves_local_interpolations(tmp_path, monkeypatch, choice, extra):
    from vllm_omni.engine.stage_init_utils import load_omni_transfer_config_for_model

    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", "python")
    deploy = tmp_path / "deploy.yaml"
    deploy.write_text(
        f"base_config: missing.yaml\nopts: {{implementation: {choice}}}\nconnectors:\n  edge:\n    extra: {extra}\n"
    )
    if choice == "python":
        assert load_omni_transfer_config_for_model("demo", str(deploy)) is None
    else:
        with pytest.raises(FileNotFoundError):
            load_omni_transfer_config_for_model("demo", str(deploy))


@pytest.mark.parametrize("reference", ["x", ["x"]])
def test_model_transfer_loader_malformed_reference_cannot_hide_native_selection(tmp_path, monkeypatch, reference):
    from vllm_omni.engine.stage_init_utils import load_omni_transfer_config_for_model

    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", "python")
    deploy = tmp_path / "deploy.yaml"
    deploy.write_text(
        yaml.safe_dump(
            {
                "connectors": {"x": {"name": "SharedMemoryConnector", "extra": {"implementation": "rust"}}},
                "stages": [{"stage_id": 0, "output_connectors": reference}],
            }
        )
    )
    with pytest.raises(AttributeError):
        load_omni_transfer_config_for_model("demo", str(deploy))


@pytest.mark.parametrize("choice", ["rust", "python"])
@pytest.mark.parametrize("level", ["field", "extra", "spec", "connectors", "literal", "stage"])
def test_model_transfer_loader_unrelated_interpolation_does_not_change_choice(tmp_path, monkeypatch, choice, level):
    from vllm_omni.engine.stage_init_utils import load_omni_transfer_config_for_model

    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", "python")
    extra = {
        "field": {"implementation": "${opts.implementation}"},
        "literal": {"implementation": choice},
    }.get(level, "${opts}")
    spec = {"name": "SharedMemoryConnector", "extra": extra}
    links = {"edge": "${spec}" if level == "spec" else spec}
    raw = {
        "opts": {"implementation": choice},
        "unrelated": "${missing_key}",
        "spec": spec,
        "links": links,
        "connectors": "${links}" if level == "connectors" else {} if level == "stage" else links,
        "stages": [{"stage_id": 0, "output_connectors": {"to_stage_1": "${spec}" if level == "stage" else "edge"}}],
    }
    deploy = tmp_path / "deploy.yaml"
    deploy.write_text(yaml.safe_dump(raw))
    if choice == "python":
        assert load_omni_transfer_config_for_model("demo", str(deploy)) is None
    else:
        with pytest.raises(Exception, match="missing_key") as error:
            load_omni_transfer_config_for_model("demo", str(deploy))
        assert type(error.value).__name__ == "InterpolationKeyError"


@pytest.mark.parametrize("choice", ["rust", "python"])
def test_model_transfer_loader_bad_scalar_retains_merged_extra(tmp_path, monkeypatch, choice):
    from vllm_omni.engine.stage_init_utils import load_omni_transfer_config_for_model

    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", "python")
    deploy = tmp_path / "bad-scalar.yaml"
    deploy.write_text(
        f"note: !!int invalid\nopts: &opts {{implementation: {choice}}}\n"
        "connectors: {edge: {extra: {<<: *opts}}}\n"
    )
    if choice == "python":
        assert load_omni_transfer_config_for_model("demo", str(deploy)) is None
    else:
        with pytest.raises(ValueError):
            load_omni_transfer_config_for_model("demo", str(deploy))


@pytest.mark.parametrize(
    "section",
    [
        {"connectors": {}, "stages": [{"stage_id": 0, "output_connectors": {"to_stage_1": "${spec}"}}]},
        {"stages": "${stages_ref}"},
        {"stage_args": "${stages_ref}"},
        {"stages": ["${stage}"]},
        {"stages": [{"input_connectors": "${inputs}"}]},
        {"stages": [{"output_connectors": "${outputs}"}]},
        {"runtime": "${runtime_ref}"},
        {"platforms": "${platforms_ref}"},
        {"platforms": {"cuda": "${section}"}},
        {"connectors": "${links}"},
        {"connectors": {"edge": "${spec}"}},
        {"connectors": {"edge": {"extra": "${opts}"}}},
    ],
)
def test_model_transfer_loader_unknown_connector_choice_after_grammar_failure(tmp_path, monkeypatch, section):
    from vllm_omni.engine.stage_init_utils import load_omni_transfer_config_for_model
    from vllm_omni.platforms import current_omni_platform

    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", "python")
    monkeypatch.setattr(current_omni_platform, "device_name", "cuda")
    deploy = tmp_path / "bad-grammar.yaml"
    raw = {
        "unrelated": "${missing_key",
        "spec": {"name": "SharedMemoryConnector", "extra": {"implementation": "rust"}},
        **section,
    }
    deploy.write_text(yaml.safe_dump(raw))
    with pytest.raises(Exception, match="missing|mismatched|EOF") as error:
        load_omni_transfer_config_for_model("demo", str(deploy))
    assert type(error.value).__name__ == "GrammarParseError"


@pytest.mark.parametrize("platform", ["cuda", "npu", None])
@pytest.mark.parametrize("legacy", [False, True])
def test_platform_connector_overrides_merge_without_mutating_input(monkeypatch, platform, legacy):
    from vllm_omni.platforms import current_omni_platform

    monkeypatch.setattr(current_omni_platform, "device_name", platform)
    connectors = {"shm": {"name": "SharedMemoryConnector", "extra": {"common": 1, "tuned": False}}}
    stages = [
        {"stage_id": 0, "output_connectors": {"to_stage_1": "shm"}},
        {"stage_id": 1, "input_connectors": {"from_stage_0": "shm"}},
    ]
    config = (
        {"runtime": {"connectors": connectors}, "stage_args": stages}
        if legacy
        else {
            "connectors": connectors,
            "stages": stages,
        }
    )
    config["platforms"] = {"cuda": {"connectors": {"shm": {"extra": {"tuned": True}}}}}
    original = deepcopy(config)
    transfer = load_omni_transfer_config(config_dict=config)
    spec = transfer.connectors[("0", "1")]
    assert spec.name == "SharedMemoryConnector"
    assert spec.extra["common"] == 1
    assert spec.extra["tuned"] is (platform == "cuda")
    assert config == original


@pytest.mark.parametrize(
    ("platform", "connector_name"),
    [
        ("xpu", "SharedMemoryConnector"),
        ("cuda", "MooncakeTransferEngineConnector"),
        ("npu", "MooncakeTransferEngineConnector"),
    ],
)
def test_hunyuan_xpu_connector_uses_the_platform_overlay(monkeypatch, platform, connector_name):
    from vllm_omni.platforms import current_omni_platform

    monkeypatch.setattr(current_omni_platform, "device_name", platform)
    deploy = Path(__file__).resolve().parents[3] / "vllm_omni" / "deploy" / "hunyuan_image_3_moe.yaml"
    config = load_omni_transfer_config(config_path=deploy)
    assert config.connectors[("0", "1")].name == connector_name


def test_multihop_shm_first_writes_share_deployment_scope(tmp_path, mocker):
    import torch
    from vllm.config import VllmConfig

    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.diffusion.worker.diffusion_model_runner import DiffusionModelRunner
    from vllm_omni.distributed.omni_connectors.kv_transfer_manager import OmniKVTransferManager

    transfer = load_omni_transfer_config(
        config_dict={
            "connectors": {"shm": {"name": "SharedMemoryConnector"}},
            "stages": [
                {"stage_id": 0, "output_connectors": {"to_stage_1": "shm"}},
                {
                    "stage_id": 1,
                    "input_connectors": {"from_stage_0": "shm"},
                    "output_connectors": {"to_stage_2": "shm"},
                },
                {"stage_id": 2, "input_connectors": {"from_stage_1": "shm"}},
            ],
        },
        deployment_scope=str(tmp_path),
    )
    assert transfer is not None
    assert set(transfer.connectors) == {("0", "1"), ("1", "2")}
    with ExitStack() as stack:
        managers = []
        for stage_id, role in enumerate(("sender", "sender", "receiver")):
            config, source, destination = resolve_omni_kv_config_for_stage(transfer, stage_id)
            assert config is not None
            assert config["type"] == "SharedMemoryConnector"
            assert config["role"] == role
            assert config["wakeup_scope"] == str(tmp_path)
            kv_config = {
                "stage_id": stage_id,
                "connector_config": config,
                "omni_from_stage": source,
                "omni_to_stage": destination,
                "engine_input_source": [stage_id - 1] if stage_id else [],
            }
            od_config = OmniDiffusionConfig(stage_id=stage_id, omni_kv_config=kv_config)
            if stage_id == 0:
                manager = OmniKVTransferManager.from_od_config(od_config)
            else:
                runner = DiffusionModelRunner(mocker.Mock(spec=VllmConfig), od_config, torch.device("cpu"))
                manager = runner.kv_transfer_manager
                assert manager is not None
            stack.callback(manager.close)
            managers.append(manager)

        for src, dst in ((0, 1), (1, 2)):
            edge = (str(src), str(dst))
            assert managers[src].send_stages == managers[dst].recv_stages == edge
            key = f"{tmp_path.name}-hop-{src}"
            assert managers[src].connector.put(*edge, key, {"hop": src})[0]
            assert managers[dst].connector.get(*edge, key)[0] == {"hop": src}


def test_h3_agkv2_first_write_and_inline_decoder(tmp_path, monkeypatch, mocker):
    import torch
    from vllm.config import VllmConfig

    from vllm_omni.config.omni_config import VllmOmniConfig
    from vllm_omni.diffusion.worker.diffusion_model_runner import DiffusionModelRunner
    from vllm_omni.distributed.omni_connectors.kv_transfer_manager import OmniKVTransferManager
    from vllm_omni.engine.stage_init_utils import (
        build_diffusion_config,
        extract_stage_metadata_from_omni_stage_config,
        inject_kv_stage_info,
    )
    from vllm_omni.entrypoints.utils import inject_omni_kv_config
    from vllm_omni.model_executor.models.minimax_h3.pipeline import MINIMAX_H3_DECODE_PIPELINE
    from vllm_omni.platforms import current_omni_platform

    path = get_deploy_config_path("minimax_h3_disaggregated_16card_agkv2.yaml")
    stages = VllmOmniConfig.from_pipeline_config(MINIMAX_H3_DECODE_PIPELINE, deploy_config_path=str(path)).stage_configs
    transfer = load_omni_transfer_config(path, deployment_scope=str(tmp_path))
    assert transfer is not None
    assert set(transfer.connectors) == {("0", "1")}
    (tmp_path / "FL2VA").mkdir()
    monkeypatch.setenv(current_omni_platform.device_control_env_var, ",".join(map(str, range(16))))
    with ExitStack() as stack:
        managers = []
        for stage in stages:
            config, source, destination = resolve_omni_kv_config_for_stage(transfer, stage.stage_id)
            if config is not None:
                assert source is not None and destination is not None
                inject_omni_kv_config(stage, config, source, destination)
            inject_kv_stage_info(stage, stage.stage_id, stages)
            if stage.stage_id == 0:
                manager = OmniKVTransferManager.from_model_config(stage.connector_config)
            else:
                metadata = extract_stage_metadata_from_omni_stage_config(stage)
                od_config = build_diffusion_config(str(tmp_path), stage, metadata)
                if stage.stage_id == 1:
                    assert od_config.stage_input_payload_keys == ("encoder_output",)
                    assert not od_config.stage_output_payload_keys
                else:
                    assert not od_config.stage_input_payload_keys
                runner = DiffusionModelRunner(mocker.Mock(spec=VllmConfig), od_config, torch.device("cpu"))
                manager = runner.kv_transfer_manager
                assert manager is not None
            stack.callback(manager.close)
            managers.append(manager)

        encoder, dit, decoder = managers
        assert encoder.send_stages == dit.recv_stages == ("0", "1")
        assert encoder.connector.stage_id == 0
        key = f"{tmp_path.name}-conditioning"
        assert encoder.connector.put("0", "1", key, {"encoder_output": 1})[0]
        assert dit.connector.stage_id == 1
        assert dit.connector.get("0", "1", key)[0] == {"encoder_output": 1}
        assert decoder.config.connector_config is None
        assert decoder.connector is None


def get_config_files():
    """Helper to find config files."""
    # Go up two levels from 'tests/distributed/omni_connectors' (approx) to 'vllm-omni' root
    # Adjust based on file location: vllm-omni/tests/distributed/omni_connectors/test_omni_connector_configs.py
    # This file is 4 levels deep from root if we count from tests?
    # vllm-omni/tests/distributed/omni_connectors -> parent -> distributed -> parent -> tests -> parent -> vllm-omni
    # Let's use resolve to be safe.

    # Path(__file__) = .../vllm-omni/tests/distributed/omni_connectors/test_omni_connector_configs.py
    # .parent = omni_connectors
    # .parent = distributed
    # .parent = tests
    # .parent = vllm-omni

    base_dir = Path(__file__).resolve().parent.parent.parent.parent
    config_dir = base_dir / "vllm_omni" / "model_executor" / "stage_configs"

    if not config_dir.exists():
        return []

    return list(config_dir.glob("qwen*.yaml"))


# Collect files at module level for parametrization
config_files = get_config_files()


@pytest.mark.parametrize(
    ("role", "stage_id", "receives", "sends"),
    [
        ("sender", 0, False, True),
        ("receiver", 1, True, False),
        ("none", 1, False, False),
        (None, 0, True, False),
        (None, None, True, True),
    ],
)
def test_stage_chunk_direction_helpers(role, stage_id, receives, sends):
    extra = {} if role is None else {"role": role}
    model_config = SimpleNamespace(
        stage_id=stage_id,
        stage_connector_config={"extra": extra},
    )

    assert stage_receives_chunks(model_config) is receives
    assert stage_sends_async_output(model_config) is sends


@pytest.mark.skipif(len(config_files) == 0, reason="No config files found or directory missing")
@pytest.mark.parametrize("yaml_file", config_files, ids=lambda p: p.name)
def test_load_qwen_yaml_configs(yaml_file):
    """
    Scan and test loading of all qwen*.yaml config files.
    This ensures that existing stage configs are compatible with the OmniConnector system.
    """
    print(f"Testing config load: {yaml_file.name}")
    try:
        # Attempt to load the config
        config = load_omni_transfer_config(yaml_file)

        assert config is not None, "Config should not be None"

        # Basic validation
        # Note: Some configs might not have 'runtime' or 'connectors' section if they rely on auto-shm
        # but the load function should succeed regardless.

        # If the config defines stages, we expect connectors to be populated (either explicit or auto SHM)
        # We can't strictly assert len(config.connectors) > 0 because a single stage pipeline might have 0 edges.

        print(f"  -> Successfully loaded. Connectors: {len(config.connectors)}")

    except Exception as e:
        pytest.fail(f"Failed to load config {yaml_file.name}: {e}")

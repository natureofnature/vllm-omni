# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Stock hardware declarations stay unchanged when a native profile is unavailable."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from vllm_omni import platforms
from vllm_omni.engine.stage_init_utils import load_omni_transfer_config_for_model

pytestmark = [pytest.mark.cpu, pytest.mark.core_model]

ROOT = Path(__file__).resolve().parents[3]
BACKEND = "VLLM_OMNI_CONNECTOR_BACKEND"


def _load(stem):
    path = ROOT / "vllm_omni/deploy" / f"{stem}.yaml"
    return load_omni_transfer_config_for_model(stem, str(path), "profile-check")


@pytest.mark.parametrize("platform", ["cuda", "npu"])
def test_hunyuan_rdma_remains_explicit_on_both_stock_platforms(monkeypatch, platform):
    monkeypatch.setattr(platforms, "current_omni_platform", SimpleNamespace(device_name=platform))
    monkeypatch.delenv(BACKEND, raising=False)
    name = "hunyuan_image_3_moe"
    edge = _load(name).connectors[("0", "1")]
    assert edge.name == "MooncakeTransferEngineConnector"
    assert edge.extra["protocol"] == "rdma"
    monkeypatch.setenv(BACKEND, "rust_full")
    with pytest.raises(ValueError, match="Mooncake RDMA provider is not qualified") as exc:
        _load(name)
    profile = "rust/examples/hunyuan_image_3_moe_mooncake_tp2.yaml"
    assert profile in str(exc.value) and "excludes TP4" in str(exc.value)
    example = yaml.safe_load((ROOT / profile).read_text())
    (pair,) = example["connectors"].values()
    assert pair["extra"]["protocol"] == "tcp"
    assert pair["extra"]["memory_pool_device"] == "cpu"
    assert "paired_kv_layout" in pair["extra"]


def test_mori_auto_requires_distinct_supervised_links(monkeypatch):
    monkeypatch.delenv(BACKEND, raising=False)
    name = "qwen3_omni_moe_mori_intranode"
    links = _load(name).connectors
    assert set(links) == {("0", "1"), ("1", "2")}
    for edge in links.values():
        assert edge.name == "MoriTransferEngineConnector"
        assert edge.extra["backend_type"] == "xgmi" and edge.extra["host"] == "auto"
    monkeypatch.setenv(BACKEND, "rust_full")
    with pytest.raises(ValueError, match="MoRI XGMI rejects host=auto") as exc:
        _load(name)
    profile = "rust/examples/qwen3_omni_moe_mori_xgmi.yaml"
    assert profile in str(exc.value) and "supervised" in str(exc.value)
    example = yaml.safe_load((ROOT / profile).read_text())
    features, audio = (entry["extra"] for entry in example["connectors"].values())
    assert features["control_key_env"] != audio["control_key_env"]
    for link in (features, audio):
        assert link["experimental_read"] is True and link["protocol"] == "xgmi"
        assert link["host"] == link["receiver_host"] == "127.0.0.1"
        assert link["sdk_sha256"] and link["sdk_hip_sha256"]

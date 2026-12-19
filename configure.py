"""Generate one run-specific AURA deployment in a disposable checkout."""

import os
import sys
from pathlib import Path

import yaml

from aura_bench_counts import select_service

method = sys.argv[1]
assert method in {"baseline", "dflash"}
folder = Path(os.environ["AURA_RUN_DIR"]).resolve() / "runs" / method
folder.mkdir(parents=True, exist_ok=False)
base = Path("vllm_omni/deploy/aura_omni_v2_2gpu.yaml")
config = yaml.safe_load(base.read_text())
if method == "dflash":
    patch = yaml.safe_load(base.with_stem(base.stem + "_dflash").read_text())
    assert patch["base_config"] == base.name
    config["stages"][1].update(patch["stages"][0])
config["duplex_session"]["collect_stats"] = True
(folder / "deploy.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
select_service(folder, method)

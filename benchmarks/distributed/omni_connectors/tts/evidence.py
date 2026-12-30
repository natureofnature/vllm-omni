# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Read-only server provenance and scope audit for a connector measurement."""

import hashlib
import json
import sys
import time
from pathlib import Path


def file_hash(p):
    h = hashlib.sha256()
    with open(p, "rb") as src:
        for chunk in iter(lambda: src.read(8 * 1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def files(src, model):
    src = Path(src)
    model = Path(model)
    for base, dirs in ((src, ("vllm_omni", "rust", "benchmarks/distributed/omni_connectors")), (model, (".",))):
        for sub in dirs:
            for p in sorted((base / sub).rglob("*")):
                if (
                    p.is_file()
                    and "__pycache__" not in p.parts
                    and p.suffix not in (".pyc", ".log")
                    and ".pytest_cache" not in p.parts
                ):
                    yield ("code/" if base == src else "model/") + str(p.relative_to(base)), p
    for n in ("_omni_shm.so", "_omni_shm.build.json", "REV", "TREE", "pyproject.toml", "setup.py"):
        yield "code/" + n, src / n
    for p in sorted(Path(__file__).parent.iterdir()):
        if p.suffix in (".py", ".sh"):
            yield "harness/" + p.name, p


def snapshot(src, model, output):
    evidence = {name: file_hash(p) for name, p in files(src, model)}
    if len(evidence) <= 500 or not any(n.startswith("model/") and n.endswith(".safetensors") for n in evidence):
        raise ValueError("missing source or weights")
    Path(output).write_text(json.dumps(evidence, sort_keys=True, indent=1) + "\n")


def clean(folder):
    d = Path(folder)
    r = d / "results.jsonl"
    if not r.is_file() or not r.stat().st_size:
        sys.exit("no start record for scope")
    with r.open() as f:
        start = json.loads(f.readline())
    marker = hashlib.sha256(start["scope"].encode()).hexdigest()[:24]

    def leftovers():
        paths = [p for p in Path("/dev/shm").iterdir() if p.name.startswith("omni_shm_") and marker in p.name]
        return [(p.name, sum(1 for _ in p.iterdir()) if p.is_dir() else None) for p in paths]

    baseline = leftovers()
    for _ in range(40):
        if not leftovers():
            break
        time.sleep(0.1)
    after = leftovers()
    data = dict(
        scope=start["scope"], hash=marker, initial=baseline, after=after, deploy_sha256=file_hash(d / "deploy.yaml")
    )
    (d / "cleanup.json").write_text(json.dumps(data, sort_keys=True) + "\n")
    if after:
        sys.exit(f"scope remained: {after}")


if __name__ == "__main__":
    if sys.argv[1] == "scope":
        clean(sys.argv[2])
    elif sys.argv[1] == "snapshot":
        snapshot(*sys.argv[2:])
    else:
        raise ValueError(sys.argv[1])

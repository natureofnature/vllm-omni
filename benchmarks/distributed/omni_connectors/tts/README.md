# Reproduce the Qwen3-TTS CustomVoice SHM campaign

Compare Python (A), Rust transport (D) and Rust transport plus payload processing (E) on one GPU.
Use the [Qwen3-Omni release procedure](../qwen3_omni.md#pin-the-build) for each pinned build.

## Prepare the environment

Use a Linux host with Bash, GNU coreutils, awk, Git, taskset, lscpu, nvidia-smi, accessible procfs and sysfs,
and writable shared memory at `/dev/shm`. Install Rust with Cargo, a C/C++ toolchain for vendored ZeroMQ,
a native linker and Python development headers.
Use a normal, unoptimized Python environment with the checkout's CUDA and TTS dependencies and vLLM-Omni
plugin registration. Reference versions were Python 3.12.13, vLLM 0.36.0, PyTorch 2.14.0, Transformers 5.22.0,
NumPy 2.3.5, PyYAML 6.0.5, psutil 7.2.2 and SoundFile 0.14.0 with libsndfile. Keep the environment fixed.

Cache complete Hub snapshots before going offline. Keep each revision directory name and its blob links.

```bash
set -euo pipefail
small=85e237c12c027371202489a0ec509ded67b5e4b5
large=0c0e3051f131929182e2c023b9537f8b1c68adfe
fetch='import sys, huggingface_hub as h; print(h.snapshot_download(sys.argv[1], revision=sys.argv[2]))'
model06=$(python -c "$fetch" Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice "$small")
model17=$(python -c "$fetch" Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice "$large")
```

## Pin source and extension

Start at the clean repository root of the fork with this guide. Set `WORK` to a fresh absolute directory
outside the checkout. The measured source predates the harness. Keep the newer tools directory separate.
Use one immutable archive and the same interpreter for all arms, including A. Keep the archive hash and build log.
The harness checks file stability but cannot establish that an arbitrary archive matches its declared Git tree.

```bash
test -z "$(git status --porcelain)"
REVISION=fb8a10cc2cbb610137756ff2db717d9ac305497c
TTS_TOOLS="$PWD/benchmarks/distributed/omni_connectors/tts"
rev=$(git rev-parse "${REVISION:?}^{commit}")
tools=${TTS_TOOLS:?}
test "${WORK:?}" = "$(realpath -m "$WORK")"
mkdir -p "$WORK/src"
git archive --format=tar -o "$WORK/source.tar" "$rev"
sha256sum "$WORK/source.tar" > "$WORK/source.sha256"
tar -xf "$WORK/source.tar" -C "$WORK/src"
git rev-parse "$rev" > "$WORK/src/REV"
git rev-parse "$rev^{tree}" > "$WORK/src/TREE"
cd "$WORK/src"
src=$PWD
bin=benchmarks/distributed/omni_connectors
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$src${PYTHONPATH:+:$PYTHONPATH}"
PYO3_PYTHON=$(command -v python)
export PYO3_PYTHON CARGO_TARGET_DIR="$WORK/target"
cargo build --manifest-path rust/Cargo.toml --locked --release --all-features -p omni-connector-py > "$WORK/build.log" 2>&1
lib="$CARGO_TARGET_DIR/release/lib_omni_shm.so"
cp "$lib" _omni_shm.so
python "$bin/qwen3_campaign.py" --record-build "$lib"
suite=6169870a8da3bc85bb4e579ed57c91c647be86d034daf17ac0b1fad18f7d505e
(cd "$tools" && echo "$suite  SHA256SUMS" | sha256sum -c - && sha256sum -c SHA256SUMS)
cp "$tools/SHA256SUMS" "$WORK/harness.sha256"
```

The harness digest excludes this README. Retain the six original scripts for replay. Check the generated
`_omni_shm.build.json` against `REV`, `TREE`, the release profile and Cargo artifact before launch.

## Reserve and launch

Reserve one idle full CUDA GPU for the entire campaign. The reference used an NVIDIA L20X with driver 570.133.20.
Use a compatible CUDA runtime and driver. Set `GPU_UUID` to one full GPU UUID visible to both CUDA and nvidia-smi.
Launch directly from Bash with no distributed launcher or inherited rank settings. Each stage uses one rank
(world size 1) on logical device 0. Each launch needs no other compute clients and at most 512 MiB used before and after.

Inspect `nvidia-smi topo -m`, `lscpu -e=CPU,CORE,SOCKET,NODE` and `taskset -pc $$`. Set `CPUS` to a Linux
CPU list, one thread per physical core. Leave a separate physical core in the parent mask for observation.
The reference used 32 physical cores, 16 per NUMA node. Keep affinity fixed and record locality and memory binding.

```bash
unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE MASTER_ADDR MASTER_PORT
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${GPU_UUID:?}"
nvidia-smi -i "$GPU_UUID" --query-gpu=uuid,name,pci.bus_id,memory.total,driver_version --format=csv
python -c 'import torch; assert torch.cuda.is_available() and torch.accelerator.device_count() == 1'
for model in "$model06" "$model17"; do
  for delivery in stream full; do
    flags=()
    if [[ $delivery == full ]]; then flags+=(--full); fi
    out="$WORK/$(basename "$model")-$delivery"
    bash "$tools/series.sh" "$src" "$model" "$out-verify" verify "$delivery" "${CPUS:?}"
    python "$tools/results.py" "$out-verify" --verify "${flags[@]}"
    bash "$tools/series.sh" "$src" "$model" "$out" run "$delivery" "$CPUS"
    python "$tools/results.py" "$out" "${flags[@]}"
  done
done
```

## Validate the evidence

Verification runs three instrumented smoke tests. A run repeats those checks and adds two Python controls
around six blocks covering all six A/D/E permutations, for 23 launches. Each measured launch warms up with
one then eight requests, followed by eight sequential and 32 concurrency-eight requests. The driver cycles
eight English and Chinese texts, seeds each request with 42 plus its index and samples 64 tokens per Talker request.
Both stages use eager execution and atomic SHM. At 24 kHz the full mode produces one array of 120,960
samples (5.04 s). Streaming produces four arrays of 1,920, 48,000, 48,000 and 24,960 samples for a total of
122,880 (5.12 s). Compare backends within each mode. The two modes differ by one 80 ms frame.

Require zero exit status from both scripts. Keep the entire output directory, including host observations,
before/after manifests, `progress.log`, per-launch logs, YAML, cleanup checks, JSONL and sample WAVs.
Inspect `report.json` for paired changes, control drift and PCM counts. Hash differences can pass.
Preserve failed runs. Use a fresh output directory for each retry.

Each timed streaming C8 p99 estimate uses 96 inter-chunk intervals (32 requests with three gaps each).
The separate proof launches use eight C8 requests and contribute no observations to the comparison.
The linear percentile interpolates between the two largest observations. Report this tail as descriptive.
`results.py` reports the raw control values and intervals. Apply the
[experiment plan](../results/experiment-plan.md#comparisons) separately. Treat a result as inconclusive
if its interval includes zero or its absolute effect is at most the absolute change from the first
Python control to the last. This harness has no injected-delay calibration.

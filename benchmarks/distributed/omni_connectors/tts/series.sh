#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

# One campaign per allocation. Run in a prepared, offline Python environment.
set -euo pipefail
umask 077
ulimit -c 0
if [[ $# != 6 ]]; then
    echo "Usage: bash series.sh SOURCE MODEL OUTPUT verify|run stream|full CPU_LIST" >&2
    exit 2
fi
src=$(realpath -e "$1")
model=$(realpath -e "$2")
tools=$(cd "$(dirname "$0")" && pwd)
out=$(realpath -m "$3")
mode=$4
delivery=$5
export OMNI_BENCH_CPUS=$6
[[ "$mode" == verify || "$mode" == run ]]
[[ "$delivery" == stream || "$delivery" == full ]]
[[ -n "$CUDA_VISIBLE_DEVICES" && "$CUDA_VISIBLE_DEVICES" != *,* ]]
test -s "$src/_omni_shm.build.json" && test -s "$src/_omni_shm.so" || exit 8
test -f "$model/config.json"
mkdir -m700 "$out"
exec >"$out/progress.log" 2>&1
watch_pid=""
done_run() {
    local rc=$?
    if test -n "$watch_pid"; then
        kill -TERM "$watch_pid" 2>/dev/null || rc=82
        wait "$watch_pid" || rc=83
    fi
    printf "%s\n" "$rc" >"$out/status"
    exit "$rc"
}
trap done_run EXIT
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONPATH="$src${PYTHONPATH:+:$PYTHONPATH}" PYTHONDONTWRITEBYTECODE=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=1
unset OMNI_TTS_AUDIT OMNI_FIXED_FIXTURE_DIR VLLM_OMNI_CONNECTOR_TRIPWIRES
python -c 'import sys; sys.exit(sys.flags.optimize)'
cd "$src"
python "$tools/watch.py" env >"$out/environment.json"
python -u "$tools/watch.py" $$ "$out" >"$out/host.jsonl" 2>"$out/watch.stderr" &
watch_pid=$!
sha256sum "$tools/watch.py" > "$out/env.sha"
awk '{print}' /sys/devices/system/node/node*/cpulist >"$out/cpu-lists"
date -Is
echo "$CUDA_VISIBLE_DEVICES"
head -1 REV
head -1 TREE
sha256sum "$tools"/*.py "$tools"/series.sh _omni_shm.so TREE REV _omni_shm.build.json >"$out/digests"
nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=uuid,name,pci.bus_id,memory.total,driver_version --format=csv >"$out/hw.csv"
python "$tools/evidence.py" snapshot "$src" "$model" "$out/manifest.json"
lscpu >"$out/cpu.txt"
idle() {
    local attempt procs
    for ((attempt=0;attempt<40;attempt++)); do
        procs=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid --format=csv,noheader)
        if [[ -z "$procs" ]] && nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.used --format=csv,noheader,nounits |
            awk '!/^[ 0-9]+$/ || $1+0 > 512 {bad=1} END{exit (bad || NR!=1)}'; then
            return 0
        fi
        sleep 1
    done
    echo "GPU is still busy after 40 seconds"
    return 1
}
hardware() {
    date -u +%FT%T.%NZ
    head -1 /proc/loadavg
    nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=uuid,clocks.sm,clocks.mem,power.draw,temperature.gpu,memory.used,utilization.gpu --format=csv
    nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid,used_memory --format=csv,noheader
}
arm() {
    local key=$1 impl=$2 d=$out/$1 rc=0 scan=0
    shift 2
    if [[ "$delivery" == full ]]; then set -- "$@" --full; fi
    mkdir -m700 "$d"
    date -Is
    echo "$key $impl fixed $delivery $*"
    echo "$key" > "$out/current"
    sha256sum --quiet -c "$out/digests"
    idle
    hardware >"$d/initial.txt"
    local ipc
    ipc=$(mktemp -d /dev/shm/omni-rpc.XXXXXXXX)
    export VLLM_RPC_BASE_PATH=$ipc
    export CUDA_MPS_PIPE_DIRECTORY="$d/mps-pipe" CUDA_MPS_LOG_DIRECTORY="$d/mps-log"
    mkdir "$d/mps-pipe" "$d/mps-log"
    VLLM_OMNI_CONNECTOR_BACKEND="$impl" timeout -k 45 900 taskset -c "$OMNI_BENCH_CPUS" \
        python "$tools/speech.py" --arm "$impl" --model "$model" --out "$d" --sampling fixed "$@" \
        < /dev/null > "$d/run.log" 2>&1 || rc=$?
    echo "$rc" >"$d/status"
    python "$tools/evidence.py" scope "$d" || scan=$?
    idle
    hardware >"$d/final.txt"
    if ! rmdir "$ipc"; then echo "See remaining IPC files in $ipc"; fi
    echo "$key $rc scan=$scan"
    if grep -n -m3 -E "panicked at|fatal Python error|Fatal Python error|Segmentation fault|EngineDeadError|EngineCore encountered a fatal|CUDA error:|Fatal runtime error" "$d/run.log" >"$d/fatal.txt"; then
        echo "worker fatal error"
        return 1
    fi
    test "$rc" = 0
    test "$scan" = 0
}
if [[ "$mode" == verify ]]; then
    for impl in rust python rust_full; do
        arm "$delivery-$impl" "$impl" --smoke --proof
    done
else
    arm pa python --smoke --proof
    arm pd rust --smoke --proof
    arm pe rust_full --smoke --proof
    arm ctl1 python
    b=0
    for order in 'python rust rust_full' 'rust_full rust python' 'rust rust_full python' \
                 'python rust_full rust' 'rust_full python rust' 'rust python rust_full'; do
        b=$((b+1))
        i=0
        for impl in $order; do
            i=$((i+1))
            arm "b$b-p$i" "$impl"
        done
    done
    arm ctl2 python
fi
python "$tools/evidence.py" snapshot "$src" "$model" "$out/manifest.after.json"
cmp "$out/manifest.json" "$out/manifest.after.json"
sha256sum --quiet -c "$out/digests"
date -Is
sha256sum --quiet -c "$out/env.sha"
python "$tools/watch.py" env > "$out/environment.after.json"
cmp "$out/environment.json" "$out/environment.after.json"
test -s "$out/host.jsonl" && test ! -s "$out/watch.stderr" || exit 61
echo completed

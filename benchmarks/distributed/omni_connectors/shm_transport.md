# Local SHM transport benchmark

Run from a clean checkout on Linux with the Python environment used for inference. Build the native extension first. Use a directory outside the checkout for the module and measurements.

```bash
out=$(mktemp -d)
export PYTHONPATH="$out:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PYO3_PYTHON=$(command -v python)
export CARGO_TARGET_DIR="$out/target"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VLLM_NO_USAGE_STATS=1 VLLM_LOGGING_LEVEL=WARNING
git rev-parse HEAD HEAD^{tree} > "$out/source.txt"
git status --porcelain >> "$out/source.txt"
cargo build --manifest-path rust/Cargo.toml --release --locked -p omni-connector-py
cp "$CARGO_TARGET_DIR/release/lib_omni_shm.so" "$out/_omni_shm.so"
python -m pytest -q tests/worker/test_connector_replay.py
python benchmarks/distributed/omni_connectors/shm_transport.py \
    --output "$out/runs.json" --blocks 5 --seed 42 --waves 200 --warmup 20
```

The replay runs the Qwen3-Omni Thinker-to-Talker processor on synthetic hidden layers. It checks keys, stream order, completion, exact serialized bytes, decoded tensors and shutdown through the standalone binding in atomic and locked mode. It does not load model weights.

## What runs

Two spawned CPU processes share one Linux SHM namespace. Each case uses a fresh deployment scope and fresh MRv2 endpoints. Use `--cores TX RX` to pin the processes to two distinct available CPU cores. Record the CPU model and avoid other workloads on those cores.

| Arm | Sender | Receiver |
| ---| ---| ---|
| A | Python save thread | Python poller |
| B | Python direct batch | Python poller |
| C | Python batch with native helper | Python poller with native claim |
| D | Rust runtime | Rust runtime and Python event bridge |

The default matrix crosses atomic and locked modes, BF16 tensor sizes of 4096, 65536 and 1048576 bytes, and widths of 1 and 16 streams. Each block shuffles the arms within each cell. Reduce the matrix for a quick check with `--sizes 4096 --widths 1 --modes atomic --blocks 1 --waves 10`. Run A and B without a native build using `--arms A B`.

A wave submits one synthetic decode tensor per stream. The same MRv2 send entry point, codec, receiver registration and scheduler sink are used across arms. The receiver checks lane, sequence, tensor equality and terminal signaling before acknowledging each wave over a separate pipe. The next wave waits for that acknowledgment. This bounds the outstanding data and represents a synchronized streaming test. It does not model unbounded producer pressure or a serving workload.

## Reading the JSON

- `ready` measures time from entering the cohort send to the scheduler sink for each chunk. Batched notifications share a timestamp. Serialization, transport, deserialization and scheduler readiness are included.
- `cohort_completion` measures the sender's return for the wave. A receiver can observe a publication first.
- `chunks_s` includes the control handshake and validation. `cpu_us_chunk` sums user and system time for both processes once, including their worker threads.
- `samples_ns` retains sender start and return times and receiver notification times for each measured wave. The script uses the same host monotonic clock and nearest-rank percentiles. Compare matched mode, size, width and block across arms.
- `fixture_bytes` and `fixture_sha256` describe a representative encoded payload. Tensor size excludes metadata. `codec` measures 100 standalone calls per serializer method and size after ten warm-ups, outside the timed runs. These estimates cannot be subtracted from the parallel pipeline timings.
- To test sensitivity to interpreter load, repeat with `--busy-us 200`. One Python thread in each endpoint targets 200 microseconds of thread CPU per millisecond, without catch-up. Actual scheduling may vary. Each endpoint reports the thread CPU spent in complete pulses as `pulse_cpu_ns`. Process CPU includes these threads. The experiment measures the effect of contention and does not isolate GIL wait time.

Each run must complete before the configured `--timeout` in seconds. A mismatched tensor, wrong sequence, missing endpoint, unsupported backend or worker failure fails the run. Retain the raw report and source manifest together.

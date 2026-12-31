# Isolated shared-memory payloads

On the two captured Qwen3-Omni streaming edges, mean time from submission
to readiness was **41.31% and 51.25% shorter** for E than for A
with atomic SHM. **Large concurrent transfers took longer.** At
1 MiB per stream and width 16, atomic E took 7.13% longer on synthetic
outputs and 47.82% longer on prebuilt payloads. These are host-side,
acknowledgement-paced results on one shared machine. They cannot predict
model latency or open-loop capacity.

[All 96 primary comparisons](shm.csv) · [Experiment plan](experiment-plan.md) ·
[Validation and earlier runs](validation.md)

## Captured edges

[A through E](../shm_pipeline.md) use the same host inputs. A is Python,
B batches in Python, C uses a Rust batch helper, D uses the Rust transport
runtime with Python payload processing and E uses the native producer,
codec, transport and receiver. D/A compares transport configurations.
E/D includes the changes in payload processing and worker scheduling.
These comparisons do not isolate the cost of an individual operation.

Edge 0 goes from Thinker to Talker. Edge 1 goes from Talker to Code2Wav.
The [replay](../qwen3_replay.py) used the final single-request example
in each of two 30B captures. Streaming emitted 23 packets on edge 0 and
four on edge 1. Full mode emitted one packet per edge.

The table gives paired percentage changes in mean ready time and
pointwise 95% intervals. Negative values mean earlier readiness.

| Mode and edge | SHM | E/A | D/A | E/D |
|---|---|---:|---:|---:|
| Stream 0 | atomic | -41.31 [-43.01, -39.57] | -22.83 [-25.31, -20.26] | -23.95 [-26.32, -21.51] |
| Stream 0 | locked | -41.75 [-44.46, -38.91] | -23.33 [-25.88, -20.68] | -24.03 [-26.82, -21.13] |
| Stream 1 | atomic | -51.25 [-53.10, -49.33] | -6.09 [-20.29, +10.64] | -48.09 [-55.95, -38.84] |
| Stream 1 | locked | -50.09 [-51.82, -48.29] | -15.17 [-20.97, -8.93] | -41.17 [-46.10, -35.78] |
| Full 0 | atomic | -9.23 [-22.34, +6.09] | +18.54 [+1.13, +38.96] | -23.43 [-30.00, -16.24] |
| Full 0 | locked | -19.98 [-30.60, -7.74] | -1.89 [-10.89, +8.02] | -18.44 [-24.42, -11.99] |
| Full 1 | atomic | -46.55 [-47.71, -45.36] | +10.48 [-5.85, +29.64] | -51.62 [-58.95, -42.99] |
| Full 1 | locked | -47.87 [-52.06, -43.31] | -2.22 [-7.88, +3.78] | -46.68 [-49.94, -43.21] |

On edge 0 in full atomic mode, E/A is inconclusive and D took longer
than A. Columns A–E show the median of ten launch means in µs. The
last column gives median total CPU per packet in µs.
Dividing medians does not reproduce the paired estimates.

| Mode and edge | SHM | A | B | C | D | E | CPU A → E |
|---|---|---:|---:|---:|---:|---:|---:|
| Stream 0 | atomic | 384.1 | 367.8 | 364.8 | 297.0 | 228.3 | 484.5 → 297.7 |
| Stream 0 | locked | 394.1 | 388.5 | 373.5 | 305.7 | 239.1 | 498.6 → 305.0 |
| Stream 1 | atomic | 862.9 | 849.9 | 873.1 | 761.6 | 420.4 | 988.1 → 521.6 |
| Stream 1 | locked | 880.5 | 864.7 | 847.7 | 761.9 | 434.3 | 1012.0 → 532.6 |
| Full 0 | atomic | 2892.3 | 2871.3 | 2709.6 | 3369.0 | 2520.1 | 3096.8 → 2649.2 |
| Full 0 | locked | 2742.4 | 2467.3 | 2468.9 | 2654.5 | 2154.2 | 2771.6 → 2163.7 |
| Full 1 | atomic | 2931.2 | 2920.1 | 2966.6 | 2944.7 | 1564.6 | 3000.9 → 1545.6 |
| Full 1 | locked | 2944.1 | 2946.6 | 2994.6 | 2942.0 | 1565.4 | 3059.1 → 1506.8 |

Before timing, all arms matched the captured Python packets on decoded
fields and tensor dtype, shape and bits. On the streaming replay,
A–D encoded 427,511 and 15,702 bytes on edges 0 and 1. E encoded 427,379
and 15,686. Full mode used 832,389 and 2,821 bytes in every arm.
Small [MessagePack maps](../../../../rust/crates/omni-connector-py/src/codec/wire.rs#L69-L80)
can use one or three header bytes. Using shorter headers for 66 maps on
edge 0 and eight on edge 1 would account for the differences. The checks
establish agreement on these inputs only. They cannot attribute any
timing change to encoding.

## Size and concurrency

Each synthetic wave submitted one BF16 Thinker decode row per stream
through the worker path. The transport control started with prebuilt
payloads. In that control E passes Python bytes to the standalone
endpoint. Synthetic and captured outputs use the internal Rust handoff.
The difference in starting points prevents attributing the gap to a
single copy or transport operation.

The largest waves illustrate why CPU and ready time need separate
measurements. Both columns give paired E/A changes in percent.

| 1 MiB × 16 | SHM | Mean ready time | CPU per packet |
|---|---|---:|---:|
| Synthetic | atomic | +7.13 [+0.42, +14.29] | -5.91 [-8.47, -3.29] |
| Synthetic | locked | +5.05 [-3.43, +14.28] | -9.01 [-11.15, -6.81] |
| Transport | atomic | +47.82 [+37.96, +58.38] | +7.22 [+4.79, +9.72] |
| Transport | locked | +41.76 [+36.66, +47.05] | +4.88 [+3.56, +6.23] |

The [CSV](shm.csv) covers both layouts, widths 1 and 16 and sizes
4 KiB, 64 KiB and 1 MiB, plus both replays. In each `candidate/reference`
pair the per-arm columns are medians of launch statistics. Ready times
and summed sender and receiver CPU are in microseconds per packet.
The p99 columns give descriptive tail latency and the last two columns
give packets per second. The short replays provide very little tail information.

## Measurement limits

- The [clock](../shm_pipeline.md#timing-and-checks) starts with
  materialized host output, including buffered steps before an emission.
  Streaming stops at scheduler notification. Full mode polls with a
  requested backoff from 10 to 500 µs. Detection delay affects full-mode
  latency and CPU, so full CPU comparisons have medians only and blank
  effect and interval fields. Ready time excludes popping and installing
  the payload, device-to-host capture and model execution.
- Throughput includes the last acknowledgement. CPU includes popping
  the payload, timed validation and the control pipe. The
  [worker counters](../summarize_shm_pipeline.py) include warm-up and
  terminal work outside the timed packets.
- Two persistent processes on a shared Xeon Platinum 8480C used CPUs
  18 and 19 on socket and NUMA node 0. Their SMT siblings were unreserved.
  A monitor on CPU 29 took 754 samples from 13.649 s before the first case
  through 13.822 s after the last. No synthetic CPU load was added.
- Each launch used fresh workers and a fresh SHM scope. Ten blocks with
  seed 42 balanced the five arms and their predecessors. Synthetic and
  transport launches used 20 warm-up and 200 measured waves. Replay ran
  once per block and arm after a separate untimed pass before block 1.
  All 1,600 cases passed, covering 242,900 waves and 2,042,900 measured
  packets. Setup and exit overlapped at 237 transitions. No measured
  windows overlapped. No matching SHM names remained. The scan logged
  no PIDs, so it cannot establish process exit.
- Each block contributes one log ratio of launch statistics. Exponentiating
  their mean and its two-sided t interval with nine degrees of freedom gives
  ratios, reported as `100 × (ratio − 1)`. Intervals spanning zero are
  inconclusive. There is no multiplicity adjustment or separate A/A drift
  control. These estimates are descriptive.

## Reproduce the design

Check out `2d0f29c40f180bcc8737015b696c80febc024147` in a clean worktree.
Build the [extension](../../../../rust/README.md) in release mode with
`--locked --all-features` and [record your own binary digest](../qwen3_omni.md#pin-the-build).
Follow the [two-process commands](../shm_pipeline.md#run) with your own
[trusted captures](../shm_pipeline.md#capture-contract) in streaming,
then full order. Original input preparation removed 34 unregistered warm-up
records per archive. Synthetic and transport cases can also run alone.
The original host used Python 3.12.13, vLLM 0.36.0, PyTorch 2.14.0+cu130
and native policy ABI 1.

Run `isofinal02` used source tree `e2ebc339eaf247c1fcf5aa1dd57028dc2e148bb5`.
The release extension was built at `293dfa7c758655ef48d9e45ebfb690e05af05cfc`
and reused unchanged for `2d0f29c4`. The records below distinguish the
original compressed measurements from the sanitized export. Raw captures
and packet archives remain private.

| Record | SHA-256 |
|---|---|
| Release extension | `d34ce9de94d8bc11661cee4a72a53916fcc13dcb39b31b9ce75dae3ae6ead6b8` |
| Build manifest at `293dfa7c` | `91bb1a3d5a5b5dee6752b555ff837e533e115ed18b6fea2ec5f931ebd8803ec3` |
| Reuse record for `2d0f29c4` | `c122a856d5bac08fa5ac7d248becf43a088ae893587e956280a4ca8887767887` |
| Manifest at `2d0f29c4` | `60c813d65309fc70fe42a6a5d3767f5cfa4141058a9b82dfbaf268450dcf8ff1` |
| Streaming input archive | `07120efb9bd02f46fcbb2e1bc2985eb4a3521c9d4ad82134bcceba75d867e006` |
| Full input archive | `e088910eed5958486a20c7d0a51ca3ce6ff37e5c02e257cac477fc306728a3a2` |
| Original `raw.json.gz` | `c978d205c37679d8ced5971c07a30e889aadd1fdebb9dc6492ef2df479fe1632` |
| Sanitized `packets.zip` | `1c96083cdfd5d59fa6f1878db3a79822d1bc4081190a80a7175a6d7bb0730be7` |
| Sanitized `release.json` | `770491611094667f78033239ee4b01e1f91d0a93ad9e18878e4c78565e7cb257` |
| Published [comparison table](shm.csv) | `7763f3d1725a93af1acb4bf7f5f589c1c31c594de7f0c796a4b85a41f53a5fe9` |

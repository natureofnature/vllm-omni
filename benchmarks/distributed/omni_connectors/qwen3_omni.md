# Qwen3-Omni end-to-end SHM measurements

[Measured results](qwen3_omni_results.md) · [Per-launch CSV](qwen3_omni_results.csv)

Use a Linux host with two visible CUDA GPUs, a local Qwen3-Omni-30B-A3B-Instruct
checkpoint and a clean checkout with the [native extension](../../../rust/docs/native-shm.md)
on `PYTHONPATH`. Build the extension with the same Python interpreter as
the engine. All arms use TP=PP=1, non-duplex speech, eager execution,
a maximum of eight sequences per stage and a 4096-token context. The
Thinker runs on logical GPU 0. Talker and Code2Wav share logical GPU 1.
The benchmark derives its deployment from the CUDA Qwen3-Omni profile,
turns off MPS and writes the resulting YAML for every launch.

## Run one arm

Run from the repository root. Set `MODEL` to a pinned local
`snapshots/<revision>` checkpoint directory and `MODEL_REVISION` to that
40-character snapshot ID. For a remote model ID the driver passes
`MODEL_REVISION` to AsyncOmni. Set `VLLM_REVISION` to the installed
vLLM release, for example `v0.36.0`. The driver checks the installed
version without the local wheel suffix.

The driver verifies commit and tree IDs against the loaded Omni package.
A checkout must have clean tracked files under `vllm_omni/` and `rust/`.
For a source archive, place the commit and tree IDs in `REV` and `TREE`
beside `vllm_omni/` and supply those values instead of using Git on the
deployment host. Those checks trust the archive manifest. Keep its
digest with your build records. Choose a fresh output directory outside
the checkout for each invocation.

```bash
export VLLM_NO_USAGE_STATS=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$PWD:$PYTHONPATH"
driver=benchmarks/distributed/omni_connectors/benchmark_qwen3_omni.py
python "$driver" --model "$MODEL" --backend python --mode atomic \
    --output-dir "$OUT" --revision "$(git rev-parse HEAD)" \
    --tree "$(git rev-parse 'HEAD^{tree}')" --vllm-revision "$VLLM_REVISION" \
    --model-revision "$MODEL_REVISION" --warmup 2 --c1 36 --c8 16 --rate 1 --label AA
```

Before warm-up the driver requests an actual backend, mode, deployment
scope and stage ID report from each worker. Every report must match the
requested configuration. The diagnostic `--label A0 --backend python`
bypasses that RPC for an unmodified build and cannot enter paired analysis.
The driver sets the same explicit seed at all stages and checks each
effective sampling configuration for that seed and DELTA output.

Use `--smoke` for a functional check with one warm-up and one measured
request. Change `--mode` to `locked` for the POSIX path. Add
`--full-payload` to disable the streaming connector. Record startup
reports and transfer counters from the engine log alongside the output.

| Arm | `--backend` | Transport |
| --- | --- | --- |
| A | `python` | Corrected Python |
| B | `python_batch` | Python batches |
| C | `rust_helper` | Synchronous Rust helper |
| D | `rust` | Rust runtime |

## Measurements

Each launch sends the same text prompt with audio and text outputs.
`results.jsonl` holds the start record, per-request events, summaries
and a final completion record. `sample.wav` contains the first measured
utterance. Each response must contain non-silent, finite samples. Compare
the returned text, audio duration and audio digest across matched runs.
An exact digest match checks identity. A different digest needs inspection.

- `c1` runs closed-loop, one request at a time. `c8` offers requests on a
  fixed schedule at `--rate` requests/s, with at most eight in flight.
  For c8 the clock starts at the scheduled arrival, including delay while
  waiting for an available slot. Inspect `start_lag_s`, indexed by request
  number, before treating runs as matched load. `saturated_arrivals`
  counts requests that reached an occupied eight-slot limit. Recalibrate
  the offered rate if this occurs.
- Time values are in seconds. The primary metric is `gap_p99`, pooled over
  intervals between consecutive user-visible audio arrivals **within**
  requests. DELTA output drains all audio tensors at once. A coalesced
  arrival counts once. A run without intervals has no gap estimate.
  `ttfa_p99` measures time to first audio. `e2e_p99` measures time to
  generator completion. Neither includes WAV encoding. Wall throughput
  includes validation and recording overhead.
- `cpu_s` records user plus system time once per PID in the post-warm-up
  process tree, including the driver. A separate sampler process starts
  after this snapshot and is excluded from the sum. `cpu_per_success`
  normalizes the sum by successful requests. `cancellations` counts
  timeouts that cancel generation and is a subset of failures.
- Memory values are in bytes. The sampler checks simultaneous RSS sums
  and live payload sizes in the exact deployment scope about every 50 ms.
  It samples PSS separately before and after each timed phase.
  Sampled peaks can miss short-lived allocations. RSS sums count shared
  pages more than once. Use the PSS snapshots for a proportional estimate.
  A zero sampled unread peak does not establish zero backlog.

## Comparison protocol

Pin the GPU pair, CPU affinity, checkpoint, libraries, driver, build and
offered rate. Run two A launches to estimate noise. Calibrate sensitivity
by setting `--label injected` and `--inject-ms` to 10% of baseline gap
p99 in milliseconds. Sensitivity requires an injection from 8% through
12% of each paired baseline p99. Native controls must identify the same
extension digest as their paired run and the measured campaign.
A seeded 20% subset of c1 arrivals is eligible for this consumer delay.
The `delayed` mask also appears in the baseline. Replay it on the baseline
timestamps to estimate the expected p99 change. Each delivery takes the
later of the current arrival and the previous delivery, then adds its
own delay. Compare that estimate with the injected run. `sensitivity`
reports the maximum absolute A/A relative change and whether the observed
positive shift exceeds it for every probe with a positive predicted shift.
An interval without detected sensitivity remains descriptive. Repeat
calibration before interpreting it as evidence of a gain.

Use independent randomized blocks, each containing all four arms, after
warm-up. Compare per-block log ratios of D to each of A, B and C. Report
the paired 95% interval transformed back to ratios, sample sizes, errors,
throughput, CPU and memory. Five blocks are a minimum. Short runs and
wide intervals remain exploratory. A 10% latency gain requires the upper
confidence bound to be at most 0.90 against every comparison arm.

## Randomization and analysis

Use SciPy and NumPy in the analysis environment. Plan the launches before
measurement. Keep each measurement campaign in a separate directory.

```bash
report=benchmarks/distributed/omni_connectors/summarize_qwen3_omni.py
python "$report" --plan 5 --order-seed 42 > "$CAMPAIGN/plan.json"
python "$report" "$CAMPAIGN" --order-seed 42 > "$CAMPAIGN/summary.json"
```

For each planned launch replace `--label AA` in the run command with
`--label main --release --block N --position P` and use the corresponding
`--backend` value. Numbers start at one. Require full lowercase Git commit
and tree IDs. Use the same model path, workload and CPU affinity across
runs. The plan uses a single seeded random generator that reshuffles a
fresh list of four arms per block. Preserve original logs and raw JSONL
alongside summaries. Run comparison after all launches finish.

### JSON records

| Record | Fields and units |
| --- | --- |
| `start` | Arguments, question, scope, source identifiers, versions, CPU set, GPU inventory, deployment and driver digests and extension digest when loaded |
| `verified` | Per-stage runtime reports and resolved sampling fields, with null reports on A0 |
| `request` | Phase, request index, start time, raw arrivals and delivered times in seconds relative to start, delay mask, text, sample count, sample rate, sample lengths per event and float audio digest |
| `error` | Request index, phase and failure description |
| `summary` | Phase totals, per-process CPU, latency percentiles in seconds, throughput in requests/s, sample count, PSS boundaries and sampled RSS and unread peaks in bytes |
| `complete` | All requested phases and shutdown completed |

Run an entire campaign sequentially on one host within the same boot.
Each JSONL record includes monotonic time `t`. The analyzer retains each
launch's start, completion and scope, verifies the observed launch order
against the plan and flags overlaps and repeated scopes. Input directory
order is irrelevant. The report groups runs by mode and streaming or
full-payload path.
The deployment digest covers the generated YAML with only the random
launch scope normalized. A mismatch excludes the block. `empty_logs`
identifies launches that failed before the start record. `runs` preserves
individual latency, throughput, failure and memory summaries. Each launch
must contain all requested warm-up and measured indices exactly once.
Measured counts, failures and cancellations must agree with the workload.

`calibration` compares A/A and predicted versus measured injection for
the eligible campaign configuration. The analyzer regenerates each delay
mask from the request index and seed. Unselected events must have zero
added delay. Selected events must show at least 99% of the requested
delay and at most 2 ms or 10% extra, whichever allowance is larger.
Incomplete logs, incorrect masks or delays, fewer than 100 c1 gaps and
changed c1 output signatures invalidate sensitivity evidence. The report
retains per-field comparison counts. `divergence` compares matching request indices for text,
sample count, chunk lengths, sample rate and waveform digest. A divergence
requires investigation before attributing a performance difference to
transport. `excluded_blocks` lists missing or duplicated arms, mismatched
hardware or workloads, unexpected launch order, failures and runs below
100 c1 gaps. `paired` contains ratios and two-sided intervals only after
at least five eligible complete blocks. The tool checks counts and p99
against the raw arrivals. It does not make an adoption decision.

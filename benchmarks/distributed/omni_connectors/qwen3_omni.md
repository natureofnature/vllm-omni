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

## Native data-plane campaign

Choose `--campaign full` to compare the corrected Python path (A,
`python`), Rust transport (D, `rust`) and the Rust producer, codec,
transport and receiver (E, `rust_full`). The separate `--full-payload`
flag changes how stages exchange data. The formal campaign uses streaming.
Keep the four-arm historical measurements in their own directory.

### Pin the build

Use one clean revision, model snapshot and release extension for all
launches. The following commands assume a Linux checkout with
`CARGO_TARGET_DIR` set to an absolute path and the release build complete.
Run the manifest command in the build job immediately after installing
the extension at the source root.

```bash
bin=benchmarks/distributed/omni_connectors
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
cp "$CARGO_TARGET_DIR/release/lib_omni_shm.so" _omni_shm.so
python "$bin/qwen3_campaign.py" --record-build "$CARGO_TARGET_DIR/release/lib_omni_shm.so"
python "$bin/summarize_qwen3_omni.py" --campaign full --plan 6 --order-seed 42 > "$CAMPAIGN/plan.json"
```

Keep the build log and archive hash with `_omni_shm.build.json`. The
manifest compares the installed bytes with Cargo's output and records
the revision, tree, Rust sources, lockfile and compiler. Trust in that
binding depends on the build job and source archive manifest. The
driver also hashes the Python controls, runner, fallback instrumentation
and benchmark protocol. The streaming report compares 14 Python modules,
including the runners, with `c9a28ab3`. It also flags any change to the
Rust crate sources, manifests and lockfile of the shared extension.
That flag covers additions for E as well as changes that affect D.
Review the differences before interpreting performance.

### Exercise fallback detection separately

Use the model, revision and device settings below. The example uses
Bash and a pinned local checkout. Change each output directory for
every launch.

```bash
driver="$bin/benchmark_qwen3_omni.py"
common=(--campaign full --model "$MODEL" --model-revision "$MODEL_REVISION"
        --vllm-revision "$VLLM_REVISION" --revision "$(git rev-parse HEAD)"
        --tree "$(git rev-parse 'HEAD^{tree}')" --mode atomic)
for arm in python rust_full; do
    python "$driver" "${common[@]}" --backend "$arm" --tripwires \
        --warmup 1 --c1 1 --c8 8 --output-dir "$CAMPAIGN/probe-$arm"
done
```

The positive control exercises the Python hooks in each phase. The I/O
loops can start before the first report, so only their cumulative counts
are required. Stages 0 and 1 own the outgoing snapshots. Stage 2
materializes audio for the client and has no outgoing connector snapshot.
E must report policy ABI 1, complete execution records, zero errors and
fallback calls, and advancing native counters on both edges. At each
settled boundary every receive authorization must match
one claim and one decode. Discarded claims fail the check. An optional
`--smoke` check runs only one measured request and
cannot replace the two concurrency probes. Keep smoke runs outside
`$CAMPAIGN` so the analyzer sees exactly two probes. Run the same probes under
locked SHM and with full payloads in separate directories for functional
validation.

### Measure the streaming arms

1. Run A with `--label AA` before block 1 and again after block 6.
   Each D release must report accepted operations and zero discarded
   claims at every stage before traffic and after every phase. Stage 1
   admits both a receive and a send per request at minimum.
2. In each planned position use `--release --block N --position P` and
   the exact `--backend` listed in the plan. The six blocks contain each
   permutation once. Each arm appears twice in each position.
3. Run A with `--label injected` and `--inject-ms` near 10 percent of
   the baseline c1 gap p99 in milliseconds. The sensitivity check covers
   consumer timing. It cannot establish server-side sensitivity.

For all timed launches use the same `--warmup 2 --c1 36 --c8 24` or a
larger, fixed c8 count. The c8 driver uses a closed loop capped at eight
requests. Omit `--rate`. The analyzer reconstructs peak and time-weighted
mean concurrency and the fraction of wall time spent at that cap,
including ramp-up and drain. A brief peak can coexist with a low mean.
Each phase ends with the same three-stage worker RPC outside the timed
interval. A bounded wait lets terminal acknowledgements settle. The
next phase clock and all requests must begin after that barrier.

The full campaign records the resolved controller graph before warmup.
The module hashes cover the orchestrator and stage client. Each launch
uses a fresh controller process. After worker quiescence at startup and
each phase boundary, the driver reads the local ABI 2 counters. PID and
the extension digest cached at first observation label each sample. A
records an absent extension explicitly when none is loaded.

All loaded controllers must start at zero. A and D must stay at zero.
Streaming E must size both placeholders once per request, including
warmup. In full-payload E, the Thinker token hook and Talker default
handoff must each record exactly one attempt, one success and zero
errors per request. Worker reports check publications and receives
independently. D must start at zero transport admissions and record
one per direction per request in full mode, at least one in streaming
mode. These checks also apply to smoke runs and descriptive full-payload
runs. Earlier full-campaign records without this evidence are diagnostic
only. The legacy protocol is unchanged.

```bash
python "$bin/summarize_qwen3_omni.py" --campaign full "$CAMPAIGN" --order-seed 42 > "$CAMPAIGN/report.json"
```

The primary comparison is E/A for c1 audio-gap p99. D/A and E/D
describe the two implementation changes. Each interval uses six
paired log ratios. The report checks a 0.90 upper bound on the primary
ratio and a 5 percent secondary margin for latency, throughput and
memory. It records CPU per successful request, sampled unread bytes,
the gap distribution by position and output differences separately.
Inspect the raw timings even when a control fails. Eligibility for this
comparison does not decide deployment or change the default backend.

For a separate descriptive full-payload study, add `--full-payload`
and omit `--release`. Use two warmups, eight sequential requests and
one burst of eight. One audio event yields zero gaps and a null
`gap_p99` with `gap_reason=not_applicable`. The same analyzer groups
these records under `atomic/full` or `locked/full`, describes each
launch and its validation issues, and leaves out paired comparisons.

## Historical four-arm measurements

Omit `--campaign` or choose `--campaign legacy` to reproduce the
historical launch plan and analysis.

### Run one arm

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

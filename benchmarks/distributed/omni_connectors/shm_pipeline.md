# Isolated SHM measurements

Run one Linux process per endpoint. The processes stay pinned for the
whole campaign and create a fresh SHM scope and fresh workers for each
case. Keep the GPU model, deployment and host-output snapshot timing in
the [end-to-end campaign](qwen3_omni.md). These measurements start with
host data already materialized. They exercise the real data planes.

| Arm | Producer and consumer | Transport |
|---|---|---|
| A | Python | Python SHM |
| B | Python | Batched Python SHM |
| C | Python | Rust batch helper |
| D | Python | Rust runtime |
| E | Rust policies and codec | Rust runtime |

## Run

Use the same clean source tree and installed release extension as the
end-to-end benchmark. Run `qwen3_campaign.py --record-build` in the
build job as described there. Select two available physical cores and
record the CPU model, NUMA placement and concurrent load separately.
One core per process serializes Python and native threads within each
endpoint. These results do not predict throughput with multicore workers.
Keep the output outside the checkout. Each invocation requires a new
output path.

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
bin=benchmarks/distributed/omni_connectors
python "$bin/shm_pipeline.py" --profiles synthetic transport replay \
  --capture "$STREAM_CAPTURE" "$FULL_CAPTURE" --cores 18 19 \
  --blocks 10 --warmup 20 --waves 200 --release --output "$OUT/raw.json.gz"
python "$bin/summarize_shm_pipeline.py" "$OUT/raw.json.gz" > "$OUT/report.json"
```

Without capture directories, omit `replay` and `--capture`. For a quick
functional check omit `--release` and use `--blocks 1 --warmup 2 --waves 3`.
Choose `--modes atomic` or `--modes locked` to isolate a wire mode. The
default runs both. Use `--busy-us N` only for a separate diagnostic that
adds a Python CPU pulse of N microseconds per millisecond per endpoint.
Disable capture hooks and fallback detection in every timed run. If a
worker fails, retain the plan and partial logs in the adjacent `.parts`
directory. The analyzer accepts complete JSON or gzip records.
Both processes record the extension's policy API version. Every E peer
must report policy ABI 1 and both configured Qwen3 edge endpoints, even
when only one direction carries traffic. A diagnostic run without
`--release` may explicitly record a null ABI when every E peer lacks
both the ABI and the execution report. The summary labels those results
as lacking edge evidence. Archives without an ABI declaration cannot
be used for E comparisons.

For D, release comparisons require both peers to show zero discarded
claims and exactly one accepted operation per packet, including warmup
waves and the synthetic terminal marker. A diagnostic archive missing
these counters on every D peer is marked `transport_counters: false`.

## Timing and checks

- **Synthetic** uses one BF16 Thinker decode row of 4 KiB, 64 KiB or
  1 MiB per stream, with 1 or 16 simultaneous streams. The first prompt
  and first decode run during warmup. The terminal marker is sent after
  timing. A base-256 sequence and lane tag in the first BF16 cells
  makes each measured row unique. Each timed wave starts before output
  reservation and submission.
  The real Qwen3 builder, queues, encoding, publication, notification,
  receive, decoding and accumulation all contribute to latency.
- **Replay** uses the final c1 request from a trusted CPU capture. For
  each edge and arm, an untimed producer first publishes to a separate
  SHM peer. After each materialized output or terminal command this peer
  checks for a packet. It verifies the decoded fields and every tensor's
  dtype, shape and bits against the original Python packets. Wire byte
  counts can differ. The timed replay groups contiguous input steps up
  to each emission. Its clock starts at the first contributing output,
  including buffered frames. A standalone terminal command can also
  emit a marker. Each full-payload edge measures the whole request as a
  single observation. Both workers run an untimed replay before block 1.
- **Transport** starts with a prebuilt payload at cohort publication.
  A–D use the same identity-control entry point as
  [the original benchmark](shm_transport.py). E calls the native codec
  and the standalone endpoint binding, including the Python bytes
  handoff. E's raw-output paths use the internal Rust handoff directly.
  Treat this control separately from the model policy measurements.

The receiver starts its CPU and wall clocks before releasing the sender.
For streaming, it timestamps each scheduler signal at sink entry. Full
mode polls `recv_full_payload_inputs` with an identical exponential
backoff in each arm. The first empty poll waits 10 microseconds and the
requested sleep is capped at 500 microseconds. Reported full latency
includes this detection delay. Its CPU medians include polling, so the
analyzer omits paired CPU intervals for full mode.
The producer waits for consumer acknowledgement after each wave.
This bounds unread traffic. The raw sender clocks are submission,
settlement and acknowledgement. The receiver records one ready clock per
lane. The consumer stamps and pops the entire wave before comparing
tensors. Ready latency stops before the return handshake. Throughput runs
from first submission through last acknowledgement. CPU per packet
includes the control pipe and timed validation. It sums both process
clocks, including worker threads. Replay hashes of delivered payloads,
terminal state and scheduling metadata are computed outside the timing
window. After the final delivery, the harness retires any epochs it owns
directly and waits up to five seconds for both workers to settle. E
reports actual policy, codec and endpoint counters, including warmup and
the terminal marker. Any remaining work or transfer failure invalidates
the case.

A Williams design over all five arms balances each position and each
immediately preceding arm within every ten blocks. Geometry order and
the mapping of arm labels use the recorded seed. Each block contributes
one observation per arm and geometry to the paired analysis. The report
gives medians of per-block measurements and, for release designs, paired
geometric ratios with 95% t intervals on log ratios. Inspect mean
ready latency and, for streaming, CPU per packet first. A small replay may have only
one or two observations in a block. Its p99 then simply picks the
largest observation. Keep the 1 MiB × 16 control visible and separate
all cases and modes. An isolated timing result alone cannot establish
an end-to-end improvement.

## Capture contract

Only open trusted local captures. Keep the original files, their hashes,
the recorder version and the exact model and source revisions with the
experiment. A recorder on a separate Python run writes OmniSerde records
as `{stage}-{sequence:06d}.msgpack`, with zero-based sequence numbers
and monotonic `time_ns`. The input is serial, non-resumable, fixed-weight
Qwen3-Omni. A warmup may precede the measured request. Each request
needs a unique internal ID and wire stream. Late publication records
are matched by wire stream.

| Event | Required information |
|---|---|
| `config` | Model stage and handoff settings, nested HF token/layer config, connector extras without scope, processor, DFlash and static-weight flags |
| `register` | Request and external IDs, prompt tokens, sampling and segment settings, relevant additional-information entries |
| `reserve_outputs`, `request_terminal` | Ordered request IDs |
| `output` | Request IDs, materialized sampled tokens, host inter-stage rows, token ranges, prefix-cache keys and any performance tags |
| `wire` | Stream, chunk index, stage/index key suffix, successful publication flag, byte count, SHA-256 and encoded reference bytes |

Record reservations before dispatch and host outputs before the plane
clears their aliases. The replay pairs each reservation with its host
output and terminalizes after the last one. It validates this
normalization against the reference packets. Original inter-token
model delays and overlap with GPU scheduling are excluded. A multi-item
builder that emits twice for a single step needs a different consumer
schedule and is rejected here.

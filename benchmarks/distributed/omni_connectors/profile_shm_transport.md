# Diagnosing SHM transport costs

Use this on Linux after collecting the [unmodified transport measurements](shm_transport.md).
The diagnostic invokes the same spawned MRv2 processes, assigned CPU cores,
requests, wave barriers, tensor comparisons and terminal checks. Timers and
thread snapshots add overhead. Keep diagnostic data in separate files and
exclude these runs from performance comparisons.

Build the native extension as in the transport benchmark. Put the extension
directory and the checkout root on `PYTHONPATH`. Select two different CPU
cores from the job's allowed set. Run once without extra load, then repeat
with a competing Python thread in each process.

```bash
diagnostic=benchmarks/distributed/omni_connectors/profile_shm_transport.py
for busy in 0 200
do
    python "$diagnostic" --output "$out/profile-$busy.json" \
        --cores "$TX" "$RX" --modes atomic --sizes 4096 1048576 \
        --widths 1 16 --warmup 5 --waves 40 --blocks 1 --busy-us "$busy"
done
```

Use `--modes locked` to repeat on the POSIX path. Both modes hook the
same anonymous-file publication function. In locked mode the region
starts after the per-key lock is acquired. Each selected region must
run at least once during the measurement window. Use at least two waves
to capture reauthorization of the next chunk after the first handoff. The input tensor has
the requested byte count. `fixture_bytes` includes serialization overhead.
Check `affinity` and `fixture_sha256` for matched inputs. A single block
helps identify where to investigate further. It cannot establish a speedup.

## Reading the JSON

Each run contains a `diagnostic` object under both `sender` and `receiver`.
The diagnostic installs wrappers inside those two processes only. They
start at the warm-up barrier and stop at the last validated wave. The
instrumented sender and receiver preserve the ordinary `ready` and
`cohort_completion` timestamps.

| Field | Interpretation |
| --- | --- |
| `regions` | Call counts and p50/p95/p99 wall and calling-thread CPU microseconds per call. The `*_us_chunk` totals divide by successful chunks, including all probes, callbacks and misses in the region. |
| `ticket_age` | Sender wall time from ticket creation to first I/O authorization on A/B/C or first native submission on D. This includes cohort construction and, on C/D, serialization. Only A uses a Python save queue. |
| `native_stalls`, `native_stall_s` | Count and elapsed seconds spent handling full or busy native submissions, including draining earlier accepted results. |
| `threads` | Per-task CPU and runnable scheduler delay from Linux `schedstat`, normalized per chunk. Only tasks present at both boundaries appear. Some kernels disable runnable delay accounting. |
| `closing_scan_cpu_ns` | Calling-thread CPU cost of the final thread snapshot, in nanoseconds. The initial snapshot precedes the timed waves. |
| `cpu_excluding_pulse_us_chunk` | Process CPU per chunk after subtracting the synthetic thread's recorded busy time and closing scan CPU. Includes timer wrappers, validation, pulse scheduling and wave barriers. |
| `copy_reference_thread_cpu` | Calling-thread CPU percentiles for 32 independent `memoryview.tobytes()` copies of the serialized fixture size, outside the timing window. Includes allocation. |

The `encode`, `decode` and `apply` regions cover OmniSerde and model-side
payload application. Compare these at both sizes before attributing any
growth to SHM. A and B expose the Python publication and claim paths.
C exposes native batch calls including Python callbacks. D exposes
`submit` (including the owned-byte copy), `authorize` and `settle`
(wait and acknowledgment). Its native `omni-send`, `omni-recv` and
`omni-timer` threads include scheduling, SHM operations and bookkeeping.

The ordinary runner fields keep their original definition, so raw process
CPU and wall duration include the closing scan. Use the adjusted diagnostic
field above for CPU comparisons. Linux scheduler counters can lag by one
tick on a running thread. Treat the main thread row as approximate,
especially for short runs at width one.

Regions can overlap or nest. Avoid summing them to reconstruct process
CPU. Copy calibration supplies a scale for comparisons. It cannot measure
the number or cost of actual copies inside each transport. D's worker CPU
cannot distinguish kernel I/O from native memory copies. The paired load
probe measures sensitivity to a competing Python thread. When pinned
to one CPU per endpoint, that thread can displace GIL-free native workers
too. The effect combines CPU scheduling and interpreter contention. Wall time minus
thread CPU also includes operating system scheduling, locks, I/O, and
explicit waits. These measurements cannot isolate time waiting for the GIL.

## Where the 1 MiB cost appeared

The two atomic runs used the [same product revision, transport runner and
CPU placement](shm_results.md#setup) on a dual-socket Xeon Platinum 8480C
host. The diagnostic wrapper was supplied separately. Each run verified
5,440 chunks across four arms, two sizes and widths 1 and 16, with five
warm-up waves and 40 measured waves per case. The table shows the
**1 MiB, 16-stream case without the competing thread**. CPU columns are
mean microseconds per chunk, adjusted for the closing scan. Ticket age
is median wall time to the arm-specific boundary described above.

| Arm | Sender CPU | Receiver CPU | Encode CPU | Decode CPU | Ticket age (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| A · corrected Python | 602 | 1,580 | 139 | 491 | 4.41 |
| B · batched Python | 558 | 1,638 | 139 | 518 | 4.11 |
| C · native helper | 1,087 | 1,725 | 562 | 243 | 12.54 |
| D · Rust runtime | 1,182 | 1,865 | 496 | 224 | 5.35 |

D used 865 µs more CPU per chunk than A. The sender accounted for
580 µs of that difference (67%). Its encode region took 496 µs at
width 16 and 96 µs at width 1. C showed a similar increase from 97 to
562 µs. Both use `serialize`, while A and B use `serialize_into`.
The isolated 1 MiB calibration put both methods near 51 µs median wall
time. The larger gap during transport warrants testing buffer reuse
under load.

D reported zero admission stalls. At width 16 its submission region
used 170 µs per chunk, including the owned-byte copy. The separate
single-copy calibration took 42 µs median sender CPU. The native send
and receive threads used 431 and 709 µs per chunk respectively. These
observations locate costs but cannot establish how much of the excess
came from copies, allocation or SHM operations. The region and thread
measurements overlap.

With the 200 µs pulse, D's combined adjusted CPU rose from 3,047 to
3,769 µs per chunk (+24%). A rose from 2,182 to 2,348 µs (+8%).
Each condition ran once. Interpret this as a contention probe with
shared CPU and interpreter effects.

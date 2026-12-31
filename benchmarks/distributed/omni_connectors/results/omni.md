# Qwen3-Omni 30B on two GPUs

## Streaming with atomic SHM

**The primary improvement criterion failed.** With one request at a time
(C1), the paired change in p99 audio gap for native processing (E)
relative to Python (A) was
**−5.50% [−15.73%, +5.97%]**. The required upper bound was −10%.
The interval includes zero, and the point estimate was smaller in
magnitude than the −5.97% change between Python controls. The data
passed validation and the delay check detected the injected signal.
These results do not establish a speedup.

[Paired estimates](omni.csv) · [Experiment plan](experiment-plan.md) ·
[Worker checks](validation.md)

### Paired comparisons

A uses Python. D adds Rust transport. E uses the native producer,
payload processing, transport and receiver. The contrasts compare
complete configurations. They cannot isolate individual operations.

Cells show percentage changes and pointwise 95% intervals. The final
column is the change from the opening to the closing Python control.
C8 used a closed loop capped at eight requests. TTFA means time to
first audio. Lower latency and CPU time are better. Higher throughput
is better.

| Phase and metric | E/A (%) | D/A (%) | E/D (%) | A/A (%) |
|---|---:|---:|---:|---:|
| C1 Gap p99 | −5.50 [−15.73, +5.97] | −5.48 [−15.78, +6.07] | −0.02 [−4.79, +4.99] | −5.97 |
| C1 Median TTFA | −2.69 [−3.90, −1.47] | −3.06 [−5.65, −0.41] | +0.38 [−2.22, +3.05] | −4.43 |
| C1 Median completion | −2.10 [−2.92, −1.27] | −2.31 [−5.47, +0.95] | +0.22 [−3.30, +3.87] | −5.12 |
| C1 Requests/s | +2.54 [−0.21, +5.36] | +3.05 [−0.96, +7.21] | −0.50 [−3.97, +3.10] | +5.15 |
| C1 CPU/request | −3.55 [−6.69, −0.31] | −3.95 [−8.43, +0.75] | +0.41 [−3.42, +4.40] | −5.70 |
| C8 Gap p99 | −4.72 [−10.02, +0.89] | −2.88 [−6.15, +0.50] | −1.89 [−6.08, +2.48] | −6.47 |
| C8 Median TTFA | −11.85 [−20.50, −2.25] | −4.27 [−14.51, +7.21] | −7.92 [−14.48, −0.86] | −7.02 |
| C8 Median completion | −3.10 [−9.20, +3.41] | −3.24 [−7.61, +1.34] | +0.14 [−5.03, +5.60] | −4.89 |
| C8 Requests/s | +2.82 [−3.41, +9.45] | +3.26 [−1.76, +8.55] | −0.43 [−5.11, +4.49] | +5.91 |
| C8 CPU/request | −2.98 [−8.60, +2.99] | −2.89 [−7.63, +2.08] | −0.09 [−3.08, +3.00] | −6.84 |

At C8 the paired median TTFA change for E/A was −11.85%.
Its interval excludes zero and its magnitude exceeds the 7.02% control
change. This secondary observation is exploratory, particularly given
the C8 audio differences below.

### Secondary criteria

The [validator](../summarize_qwen3_omni.py#L419-L432) checked E/A against
a +5% upper bound for time and memory, and a −5% lower bound for
throughput. The table gives the relevant endpoint of each 95% interval.
Both C1 p99 checks failed. This means that a
slowdown greater than 5% could not be ruled out.

| Measure | Bound | C1 | C8 |
|---|---|---:|---:|
| TTFA p99 | Upper | +11.33% **fail** | +2.98% pass |
| Completion p99 | Upper | +6.48% **fail** | +3.83% pass |
| Requests/s | Lower | −0.21% pass | −3.41% pass |
| Sampled peak RSS | Upper | +0.77% pass | +0.78% pass |
| End-of-phase PSS | Upper | +0.65% pass | +0.65% pass |

RSS is resident set size and PSS is proportional set size. TTFA p99 and
post-phase PSS come from the validator report. The compact CSV omits
those two metrics. Its eligibility flag records data validity, separate
from the primary and secondary decisions.

### Observed values

These are medians of six launch statistics per arm. The unit for times
is milliseconds. Throughput uses phase wall time. Audio throughput is
seconds of audio per elapsed second. CPU is combined user and system
time per successful request for the benchmark process and its children
present at phase start. The process meter supplied CPU values for all
23 launches. It does not isolate connector CPU.

| Metric | C1 A | C1 D | C1 E | C8 A | C8 D | C8 E |
|---|---:|---:|---:|---:|---:|---:|
| Gap p99 (ms) | 1368.68 | 1336.93 | 1341.21 | 1478.85 | 1453.85 | 1419.65 |
| TTFA p50 (ms) | 285.99 | 276.77 | 278.03 | 409.78 | 396.54 | 372.98 |
| TTFA p99 (ms) | 305.00 | 294.51 | 311.16 | 525.76 | 483.57 | 482.17 |
| Completion p50 (ms) | 3390.02 | 3304.62 | 3303.84 | 3574.27 | 3491.61 | 3501.31 |
| Completion p99 (ms) | 3486.98 | 3413.52 | 3420.71 | 3651.23 | 3548.26 | 3596.95 |
| Requests/s | 0.294 | 0.302 | 0.301 | 2.231 | 2.280 | 2.260 |
| Audio s/s | 1.501 | 1.539 | 1.533 | 11.015 | 11.257 | 11.157 |
| Real-time factor p50 | 0.665 | 0.648 | 0.648 | 0.724 | 0.707 | 0.709 |
| Mean concurrency | 0.999 | 0.999 | 0.999 | 7.967 | 7.952 | 7.962 |
| CPU ms/request | 4986.25 | 4826.81 | 4837.08 | 777.50 | 760.62 | 753.54 |
| Peak RSS (MiB) | 14148.0 | 14195.5 | 14221.5 | 14202.5 | 14251.8 | 14278.1 |
| End PSS (MiB) | 12184.0 | 12215.8 | 12227.3 | 12239.1 | 12273.3 | 12283.8 |

Mean concurrency includes ramp-up and drain. The CSV also reports median
real-time factor, computed per request as completion time divided by
audio duration. Total audio, event and output-match counts repeat
across metric rows for a given phase and contrast.

### Output agreement

Each cell counts exact matches at the same index in paired launches.
PCM hashes cover the concatenated float waveform. Counts in the sample
and length rows agree for both total samples and per-event lengths.

| Phase | Check | E/A | D/A | E/D | A/A |
|---|---|---:|---:|---:|---:|
| C1 | PCM hash | 216/216 | 216/216 | 216/216 | 36/36 |
| C1 | Samples and lengths | 216/216 | 216/216 | 216/216 | 36/36 |
| C1 | Text and sample rate | 216/216 | 216/216 | 216/216 | 36/36 |
| C8 | PCM hash | 28/144 | 35/144 | 25/144 | 4/24 |
| C8 | Samples and lengths | 143/144 | 144/144 | 143/144 | 24/24 |
| C8 | Text and sample rate | 144/144 | 144/144 | 144/144 | 24/24 |

All requests yielded four audio events at 24 kHz. In the six blocks,
all C1 and warm-up outputs contained 122,325 samples. C8 outputs had 118,485
except for **one E output in block 1, index 8**. Its last chunk was
19,200 samples instead of 15,360, adding 3,840 samples (0.16 s).
The total equalled the C1 length and the text matched. The request
stays in every applicable calculation. The C8 Python controls matched
only 4/24 PCM hashes. The causes of the length and hash differences
remain open.

Across six blocks each arm produced 864 C1 events and 1,100.925 seconds
of C1 audio. Each produced 576 C8 events, totalling 710.91 seconds for
A and D each and 711.07 seconds for E.

### Design and checks

- Two distinct L20X GPUs hosted Qwen3-Omni-30B-A3B-Instruct. Thinker
  ran on GPU 0. Talker and Code2Wav shared GPU 1. The driver used eager
  execution, TP and PP of one and CPUs 32–47 and 88–103 on a shared host.
- Two [untimed probes](../qwen3_omni.md#exercise-fallback-detection-separately)
  ran ten requests each. A exercised all seven monitored Python hooks.
  E recorded no calls to those hooks. Only these probes enabled fallback
  tracing. They cannot certify individual worker IDs or rule out every
  Python call in timed runs.
- The remaining launches were an opening A control, one A delay check,
  18 timed launches and a closing A control. Each ran two warm-ups,
  36 C1 requests and 24 C8 requests. All 1,322 requests across the 23
  launches succeeded. The six blocks ran in the order DEA, AED, DAE,
  EAD, ADE and EDA. All were retained.
- Timed E launches also checked cumulative native counters outside
  the timed phases. Each ended with 62 placeholder preparations per edge
  with 1,426 matching sends and receives on Thinker → Talker and
  248 on Talker → Code2Wav, including warm-ups. No matching SHM names
  remained in the 23 scopes and no recorded PID among the 92 was live.
- [Request timing](../benchmark_qwen3_omni.py#L448-L545) starts after
  acquiring a concurrency slot, before prompt construction. TTFA stops
  at the first audio event. Completion stops after the generator drains,
  before final waveform checks and file output. The gap p99 pools
  within-request intervals in each launch. Throughput includes work
  through request return.
- The two Python C1 gap p99 values were 1,422.27 and 1,337.37 ms.
  Adding 142.23 ms to selected consumer events produced 1,536.03 ms,
  a detectable change against both controls. This checks consumer
  sensitivity only. The injection launch contributes no timed pair.
- Each pair contributes one log ratio per block. Changes use the
  geometric mean of six ratios and two-sided t intervals with five
  degrees of freedom. There is no multiplicity adjustment. The CSV
  flags intervals containing zero and compares absolute change to
  absolute control drift separately.

### Streaming provenance

Follow the [streaming procedure](../qwen3_omni.md#measure-the-streaming-arms)
with seed 42 and the [measured build](shm.md#reproduce-the-design).
The earlier reserved run label was unavailable. No launch occurred
under it. The accepted series used the same measurement code.

| Record | Revision or SHA-256 |
|---|---|
| Source | `2d0f29c40f180bcc8737015b696c80febc024147` |
| Model | `26291f793822fb6be9555850f06dfe95f2d7e695` |
| Release extension built on `293dfa7c` | `d34ce9de94d8bc11661cee4a72a53916fcc13dcb39b31b9ce75dae3ae6ead6b8` |
| Build manifest at `293dfa7c` | `91bb1a3d5a5b5dee6752b555ff837e533e115ed18b6fea2ec5f931ebd8803ec3` |
| Reuse record | `c122a856d5bac08fa5ac7d248becf43a088ae893587e956280a4ca8887767887` |
| Measured build manifest | `60c813d65309fc70fe42a6a5d3767f5cfa4141058a9b82dfbaf268450dcf8ff1` |
| Harness manifest | `2aa045614541bc7907cf76dae64ba072032ca86aa99f9550b4b7cc4422a5e7e1` |
| Private measurement archive | `644059825a3d57f8130f6a02ea727818a9288bc9718c374f04a42f720f72dab3` |
| Streaming validator report | `c2b1e94c064b5bdb7c2d9b1ffe9463e8b79913c21017f2579d8f83f85a7b0481` |
| Streaming CSV, including header | `669e92ea49179dcd01bbd9f010b7e99b77a8c0a3beed70c7c76bbcac4b70ad24` |

## Full payload on two GPUs

**No valid result.** Neither attempt completed the required campaign.
The [CSV](omni.csv) contains only the accepted streaming series.

| Full payload comparison | E/A | D/A | E/D |
|---|---|---|---|
| C1 latency and throughput | unavailable | unavailable | unavailable |
| C8 median completion time | unavailable | unavailable | unavailable |
| C8 throughput and first audio | unavailable | unavailable | unavailable |
| Output agreement and resource use | unavailable | unavailable | unavailable |

- `qdualf01` reached the 120-minute queue limit without an allocation.
  The queue command and driver returned 1. The allocated precheck never
  ran and the postcheck returned 1 for its missing status. No model
  launched.
- `qdualf02` retained the same build, measurement code and 235-minute
  limit after allocation. Only the queue wait increased to 420 minutes.
  The campaign stopped at launch 17 of 22. All 17 launches returned 0,
  but only 16 completed the required checks. After launch 17 (`b5-p2`,
  D), scope cleanup succeeded and the GPU idle check timed out. The
  final device snapshot, fatal-error scan and offline checks for this
  launch never ran. The driver, allocation command and overall job
  returned 1. Position 3 of block 5, all of block 6 and the closing
  Python control did not run.

The cause is undetermined. The idle check can fail on a listed process,
memory above 512 MiB, an unexpected device count or a failed query.
A later snapshot cannot establish what the check saw.
The entire attempt is excluded, including both probes, the opening
control and all earlier launches. No partial result or replacement
run enters this report.

| Failure archive | SHA-256 |
|---|---|
| `qdualf01` | `4f5c76b12e3d3139cc43cf7371336d2a6cb5052280a4fde1f7fd08a81bdc5d69` |
| `qdualf02` | `6b3d67832101aed38b97e1fdf55bf69ef8155549f200604852b3f78324b94c4a` |

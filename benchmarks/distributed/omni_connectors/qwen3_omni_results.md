# Qwen3-Omni speech results on two GPUs

**Keep Python as the default.** The Rust runtime produced speech through
both connector edges in all four SHM configurations. For atomic streaming
at concurrency one (c1), the median of five per-launch p99 gaps between
audio arrivals was **1,485 ms** for Rust and **1,492 ms** for corrected Python.
The paired 95% interval against corrected Python ranged from a 5.7%
reduction to a 4.0% increase. The experiment did not establish the
required 10% improvement or a 20% CPU saving.

[Per-launch measurements](qwen3_omni_results.csv) · [Run and analysis instructions](qwen3_omni.md)

## What users experienced

The primary workload, **c1**, submitted the next request after the previous
one finished. Each launch measured 36 requests with four audio arrivals
per request, giving 108 within-request gaps. The secondary workload,
**c8**, scheduled 16 requests at one per second and allowed up to eight
to run concurrently. Actual peak concurrency ranged from four to seven
in the randomized launches. Each c8 launch yielded only 48 gaps.

Each latency below is the median of five within-launch p99 values.
First audio measures time to the first nonempty audio output. End to end
measures time to generator completion. Both start at the scheduled
arrival for c8, including queueing. Throughput includes the final drain
and validation, so the completed rate can fall below the offered rate.
At c1, the closed loop ties throughput directly to request latency.
This workload cannot independently establish serving capacity.

| Load | Connector | Audio gap (ms) | First audio (ms) | End to end (ms) | Requests/s | CPU s/request |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| c1 | A · corrected Python | 1,492 | 374 | 3,836 | 0.290 | 5.181 |
| c1 | B · batched Python | 1,507 | 426 | 3,865 | 0.284 | 5.279 |
| c1 | C · native helper | 1,483 | 364 | 3,691 | 0.287 | 5.236 |
| c1 | D · Rust runtime | 1,485 | 332 | 3,666 | 0.289 | 5.143 |
| c8 | A · corrected Python | 1,567 | 413 | 3,854 | 0.852 | 2.507 |
| c8 | B · batched Python | 1,585 | 458 | 3,898 | 0.860 | 2.489 |
| c8 | C · native helper | 1,557 | 421 | 3,795 | 0.863 | 2.466 |
| c8 | D · Rust runtime | 1,584 | 431 | 3,839 | 0.865 | 2.463 |

D had the lowest median first-audio p99 at c1. A had the lowest at c8.
At the same offered c8 rate, D used 2.463 CPU seconds per successful
request versus 2.507 for A, a 1.7% difference. No randomized launch
reached the eight-slot cap. The largest observed c8 start lag was 17.0 ms.
The short c8 phase supports only exploratory comparisons.

## How much confidence to place in the differences

Five randomized blocks each contained one fresh launch of every arm.
All five blocks qualified. For each comparator, the analysis divided
D's c1 gap p99 by that comparator's p99 in the **same block**, then
formed a two-sided Student t interval on the five log ratios. The table
reports the exponentiated mean and interval. This calculation weights
the five blocks equally, so its ratios differ from ratios of medians.

The randomized order was uneven. A ran third or fourth in every block,
and B ran first in three of five blocks. Changes in host conditions over
the course of a block could therefore affect the comparison.

| Comparison | Geometric mean ratio | Paired 95% interval |
| --- | ---: | ---: |
| D / A | 0.990 | 0.943–1.040 |
| D / B | 0.885 | 0.696–1.125 |
| D / C | 0.895 | 0.675–1.185 |

All intervals include 1.0. None has an upper bound at or below 0.90.
The B and C point estimates are especially uncertain. For example,
C's within-launch p99 ranged from 1,399 to 2,533 ms. With just 108
gaps per launch, a few slow arrivals can strongly affect p99.

Two additional c1 runs of A measured 1,433 and 1,485 ms, a maximum
relative difference of 3.62%. A third control delayed a seeded subset
of arrivals by 143.34 ms. Replaying that delay on the two baseline
traces predicted 1,549 and 1,585 ms. The measured p99 was 1,587 ms,
an increase of 10.74% and 6.87% respectively. Both increases exceeded
the variation in this single A/A pair. One injected launch and two
baselines provide limited evidence of sensitivity across runs.

## CPU, memory and output checks

CPU values sum user and system time once per serving process, including
the driver and excluding the separate memory sampler. The table shows
medians of sampled per-launch peaks. The sampler checked process-tree
RSS and unread SHM payload sizes about every 50 ms. Summed RSS can count
shared pages multiple times. A zero unread sample can miss short-lived
payloads. The largest sampled unread value in the randomized runs was
336,673 bytes.

| Arm | c1 RSS (GiB) | c8 RSS (GiB) | c1 unread (bytes) | c8 unread (bytes) |
| --- | ---: | ---: | ---: | ---: |
| A | 13.101 | 13.110 | 4,323 | 4,323 |
| B | 13.116 | 13.124 | 336,673 | 8,646 |
| C | 13.086 | 13.097 | 4,323 | 4,438 |
| D | 13.025 | 13.047 | 4,323 | 0 |

The 20 randomized launches completed 1,040 measured requests. The three
control launches completed another 156. All 1,196 succeeded, with zero
request errors or cancellations. Each launch also ran two warm-up requests.
The first control's **secondary c8 phase** logged one best-effort resource
release timeout during decoder auto-tuning. A single `py-spy` snapshot
was taken in that phase. Its peak concurrency reached eight and its end-to-end
p99 reached 56.34 s. The CSV retains that outlier. Control launches are
separate from the five randomized blocks. The primary phase ran without
that profiler.

The test repeated one fixed text prompt. Every measured response returned
the same text and 118,485 audio samples at 24 kHz. Each streaming response
had four arrivals containing 7,125, 48,000, 48,000 and 15,360 samples.
All 828 c1 float waveform digests matched. Under c8 the digests differed
for 17 of 80 D/A pairs, 24 of 80 D/B pairs and 13 of 80 D/C pairs.
Even the two A controls differed for 9 of 16 c8 pairs. Equal text, sample
counts and chunk boundaries cannot establish waveform or perceptual
equivalence. The data do not isolate a cause for this variation.

In the CSV, `peak_active` counts overlapping intervals from admission
to generator completion. `audio_digest_differences` compares request
indices with D in the same block or with the first A control for control
runs. D and the first control serve as their own references.

## Functional coverage

Each D launch including warm-up reported 1,242 sends and matching receives
from Thinker to Talker, and 216 from Talker to Code2Wav. The three stages
reported zero discarded claims, zero admission stalls and clean shutdown.
Each worker reported its actual backend, mode and scope before warm-up.

Four separate functional launches each ran one warm-up and one measured
request with D. Both locked and atomic SHM produced a playable mono WAV of
118,485 samples at 24 kHz in both streaming and full-payload modes.
Each streaming launch transferred 46 items on the first edge and eight on
the second. Each full-payload launch transferred two items per edge.
The two SHM modes produced identical WAV files within each delivery path.
Streaming and full-payload waveforms had different digests. These checks
establish functional coverage only. A post-run scan found zero matching
SHM entries across the 27 distinct deployment scopes.

## Reproduction details

We reviewed [upstream PR #12995](https://github.com/vllm-project/vllm-omni/pull/12995)
and kept the same codec and model policy across the four arms. The runs
exclude that patch. Its model changes target Qwen3-TTS, and a cached
marker alone cannot verify a live owner or a compatible SHM protocol
after a peer crashes.

- The host had two Intel Xeon Platinum 8480C sockets. The driver reported
  NVIDIA L20X devices with 143,771 MiB each and driver 570.133.20.
  All 23 timed launches used devices 0 and 6 with CPU affinity
  32–47 and 88–103. The separate atomic full-payload check used
  devices 0 and 7. The other three checks used 0 and 6.
- The workload used Qwen3-Omni-30B-A3B-Instruct snapshot
  `26291f793822fb6be9555850f06dfe95f2d7e695`, single-node TP=PP=1,
  non-duplex, eager execution, seed 42, Python 3.12.13, vLLM 0.36.0,
  PyTorch 2.14.0 and Transformers 5.22.0. Use the linked instructions
  with `--warmup 2 --c1 36 --c8 16 --rate 1 --request-timeout 600`
  and order seed 42. The corpus and hardware limit generalization.
- The measured engine revision was `c9a28ab3fac1f8f77b68d782c43a0d7d459ba4d5`
  with tree `4b196fc64f07f5332fc9d8e39f47be4235c828b0`. The separately
  supplied [driver](benchmark_qwen3_omni.py) had SHA-256
  `92f7cf6b5663bf0074d0ef6c6518d627715f8a875d1ea9db37a59813de5a8cc0`.
- The C/D extension SHA-256 was
  `9833284887a7c212cd7736afc405fe768f207cab6196e3f8199b9433aaea7a27`.
  The normalized timed deployment SHA-256 was
  `2c2dbd44c967628ba7d1770ae3bc2fc26ecbb35f5705eee008c4714cb5977853`.

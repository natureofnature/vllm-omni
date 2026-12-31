# Connector transfer results

**Keep Python as the default.** In the two-GPU Qwen3-Omni streaming
comparison, the native path missed the primary target. At concurrency
one, the p99 gap between audio events changed by **−5.50%** relative
to Python. The 95% interval [−15.73%, +5.97%] missed the required
upper bound of −10%. Python controls changed by −5.97%.

This report covers only the connector work in
[#13355](https://github.com/vllm-project/vllm-omni/issues/13355).
The [worker handoff](../../../../rust/docs/connector-handoff.md) follows
host output through payload preparation, publication, receipt, installation
and storage release. Model execution, Torch kernels and scheduling remain
in the existing stack.

## Choose the comparison

A uses Python. D adds Rust transport for ordinary worker payloads.
E (`rust_full`) also uses the native producer, codec, receiver and KV
sessions on supported routes. The ordinary CPU replay includes Python
batching (B) and a stateless Rust batch helper (C). The ratios compare
configurations on a shared host. Keep the clocks, layouts and revisions
separate.

| Study | What it measured | Evidence |
| --- | --- | --- |
| [Qwen3-Omni 30B streaming](omni.md) | Two L20X GPUs, atomic SHM. At concurrency one, first audio and completion p99 both missed the 5% margin. At concurrency eight, one output had 3,840 extra samples. The cause remains open. | [Streaming CSV](omni.csv) |
| Qwen3-Omni 30B full payload | **unavailable**. The first attempt received no allocation. The second stopped at a GPU idle check after launch 17 of 22. Both are excluded. | [Attempt history](omni.md#full-payload-on-two-gpus) |
| [Host payload replay](shm.md) | Submission to readiness. Atomic streaming edges took 41.31% and 51.25% less time with E than A. At 1 MiB × 16 in atomic mode, synthetic and prebuilt payloads took 7.13% and 47.82% longer. | [96 comparisons](shm.csv) |
| [Revision controls](controls.md) | Old and new builds paired within A and D. The order splits cannot isolate the admission fix or correct for drift. | [Paired ratios](controls.csv) |
| [Synchronous KV](kv.md) | With one outstanding transfer, E elapsed time was about 87% lower than A in each layout. Initial waits on a miss are 10 ms for A and 1 ms for E. Elapsed time includes polling and acknowledgement. Cleanup after that counts toward CPU only. This cannot establish bandwidth. | [Launch pairs](kv.csv) |
| [Validation and earlier runs](validation.md) | Worker checks, prefix reuse, TTS and BAGEL diagnostics, earlier measurements, failures and cleanup limits. | [Local checks](../../../../rust/docs/connector-handoff.md#local-checks) |

## Scope and limits

After the early `fb8a10cc2` TTS and replay results, the scope narrowed
from the [original plan](experiment-plan.md) to Qwen3-Omni for model
timing. The four new TTS timing series and optional single-GPU control
pairs were dropped. M3 used TTS and BAGEL only for untimed checks.
No earlier sample substitutes for a missing series.

For reproduction use M3, `2d0f29c40f180bcc8737015b696c80febc024147`.
It includes the Python sender shutdown fix and
[reuses the release extension built on M2](shm.md#reproduce-the-design).
Record your own binary digest. M4 changes documentation and reports only.

- Keep internal request IDs distinct until retirement. Reuse in the
  same scheduler step can discard a new payload despite a fresh stream UUID.
- Restored prefix rows matched, but the strict cold versus warm check
  failed in both arms. At concurrency eight, audio hashes also varied
  between Python controls.
- An empty scope scan establishes only that no matching names remained.
  Missing or busy keys can be polled again. A decode error after a
  destructive claim is terminal. Retaining unread Python SHM KV during
  sender shutdown requires a peer to hold the same layout and scope lock
  continuously.
- These Linux SHM observations give no guarantee for late readers,
  signal handling, other [providers](../../../../rust/docs/provider-matrix.md)
  or locked-mode model performance on M3.

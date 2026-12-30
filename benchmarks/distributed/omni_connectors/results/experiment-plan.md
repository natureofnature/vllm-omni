# Connector experiment plan

This protocol covers the expanded experimental fork. Measurements of previous revisions and pilots are available before this protocol. The following choices precede collection of the expanded release results. New claims require source, binary and workload provenance. Report earlier runs separately, including failures and drift. A later change to an active measured path requires a new series or a clear restriction of every affected claim to the measured revision.

## Comparisons

- A uses the corrected Python implementation. B batches in Python. C is the stateless Rust send helper. D runs transport in Rust with Python payload logic. E runs the native endpoint with native producer and receiver.
- Use A through E for the CPU replay. Use A, D and E for complete model runs. Evaluate E/A for the complete change, E/D for the native payload, producer and receiver work, and D/A for the transport step. Each ratio is an observed combination. Do not infer the causal effect of individual operations.
- Timing observations are paired by launch block. Use pointwise two-sided 95% t intervals on log ratios with 5 degrees of freedom for six blocks and 9 for ten. Report 100 times the ratio minus 100. Do not pool requests or infer equivalence from an interval spanning zero. Apply no multiple-comparison adjustment. Treat exploratory comparisons accordingly.
- Include full workload records for cold starts, warm-ups, proof arms, controls, restarts and timed runs in the experiment ledger. Only use complete, ordered, nonoverlapping blocks that pass the pinned validators. Log any failed launch or invalid campaign separately and restart independently. Do not drop slow blocks. Do not remove output differences from the timing denominator.
- Keep release comparisons on the same source, hardware type, affinity, model revision, load and placement within each campaign. Verify path counters and the absence of unexpected fallback. Use separate probes when instrumentation would alter the measurement. Report drift between Python controls. Treat a paired effect as inconclusive when its absolute percentage change does not exceed the absolute start-to-end A/A control change for that same metric or when its paired interval includes zero. Show both conditions independently. If a control is missing or a primary p99 sensitivity check fails, describe the estimate without drawing an adoption conclusion.

## Independent transfer

Use two pinned processes on one host, ten blocks across 32 workloads and five arms. The generator uses seed 42, shuffles workloads each block and assigns ten Williams design orders per workload, including the reversed rows. Non-replay profiles use 20 warm-up waves and 200 measured waves per launch. Replay preserves each capture once per arm and block without synthetic warm-up waves. Report mean submit-to-ready per launch for both captured edges in locked and atomic mode, streaming and full. Show the synthetic size and width sweep, including tail, CPU and throughput controls. Treat short trace tails as descriptive. Transfer includes the stages of work performed by the replay and its acknowledgement pacing. It excludes network transfer, model compute and an open-loop queue. Retain all failed validation reasons.

## Speech synthesis

Use one allocated L20X, atomic SHM, the pinned Qwen3-TTS 0.6B and 1.7B CustomVoice checkpoints and the same 64-token generation limit. Keep streaming and full separate. Each series consists of three proofs, one Python control, six launch blocks and another Python control. Use orders ADE, EDA, DEA, AED, EAD, DAE. For each timed launch measure eight C1 requests and 32 C8 requests after warm-up. C8 is the concurrency limit. Report actual occupancy.

Track C8 p99 inter-chunk gap for streaming and C8 median completion latency for full. Also report C1, first audio, throughput, real-time factor, service CPU, memory where available and the PCM comparison including A/A. A full utterance has no inter-chunk gap. Report full and streaming audio lengths separately. No injected-delay test is specified for this TTS harness. No production qualification follows from these descriptive results.

## Three-stage Qwen3-Omni

Use two allocated L20X devices with stage placement 0, 1, 1. Use two atomic path probes, a Python control at each end, six balanced permutations with plan seed 42, and a separate injected-delay launch only for streaming. The streaming campaign uses C1 with 36 requests and C8 with 24 after two warm-ups. The primary is C1 p99 inter-chunk audio gap. Use the frozen validator for the injected delay targeting 10% of the first Python baseline. Report controls even if the primary is insensitive. For full use eight C1 and eight C8 after two warm-ups, and compare C8 median completion latency from raw requests alongside throughput and first audio. Collect independent locked-mode proofs when resources permit.

If a two-GPU allocation has not materialized within two hours, prioritize one-GPU TTS and CPU replay and keep seeking a two-GPU slot. A one-GPU, three-stage colocated pilot may provide separate functional evidence only. Never count it as a two-device measurement. If a two-device run cannot complete, state exactly which revision, modes and placements were exercised.

## Decision

No default change or upstream qualification is proposed. The reference node here differs from the proposed H100s. The three-arm model study does not establish superiority against the best Python arm and C. Report negative, noisy and unavailable results, as well as remaining service, hardware and correctness gaps.

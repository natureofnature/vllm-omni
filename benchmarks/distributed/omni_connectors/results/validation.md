# Connector validation by revision

The [isolated payload measurements](shm.md) use M3. The model probes below
are untimed checks of specific handoffs on one L20X. Their observers can
force synchronization. The [earlier measurements](#earlier-measurements)
use a different runtime and stay separate.

## Worker checks

| Revision | Coverage | Result and limits |
|---|---|---|
| M1 `18e55ed5397b7696118b0a7815942301772ff68c` | [Output routing](../../../../tests/worker/test_rust_tx_output.py), [receiver installation](../../../../tests/worker/test_rust_receiver_install.py) and [worker chain](../../../../tests/worker/test_shm_worker_chain.py) | 452 local CPU passes, seven skips and 104 Rust passes. All seven skipped cases passed in the 12 L20X checks. |
| M2 `293dfa7c758655ef48d9e45ebfb690e05af05cfc` | [SHM KV retirement](../../../../tests/worker/test_rust_kv_retirement.py) and [device leases](../../../../tests/distributed/omni_connectors/test_rust_kv_device.py) | 447 host CPU passes including 22 retirement and four sharding and layout cases. Both CUDA lease checks passed on one L20X. The skipped placement case has a device result on M1 only. |
| M3 `2d0f29c40f180bcc8737015b696c80febc024147` | [Python sender shutdown](../../../../tests/worker/test_kv_sender_shutdown.py) and regressions | Local and host runs each passed the same 372 CPU cases with no skips. Four subprocess cases used Python and native readers in both layouts. No new GPU lease test. |

The M1 draft had a cancellation race, ten skips and two CUDA initialization
failures. The revised device checks covered those twelve cases. A lock
ordering issue superseded the first M2 draft before its server build.
Three draft M3 tests failed because the fixture omitted `rank_mapping`.
The counts above apply to the corrected revisions only.

M3 [reused the M2 extension](shm.md#reproduce-the-design) and changed
[Python sender shutdown](../../../../rust/docs/connector-handoff.md#shut-down-a-python-shm-kv-sender).
The Python reference includes that fix. To retain unread KV, a peer must
continuously hold the same scope and layout lock. Late joiners have no
delivery guarantee. The subprocess tests mocked base runner shutdown and
used ordinary process exit. Real signal handling remains unverified.

**Keep worker request IDs distinct through retirement.** An earlier direct
probe lost fresh data in 12 of 12 same-step collisions. All 12 distinct-ID
controls succeeded. No general ID remapping protects that case. The replay
admits each lane once per plane. The model probes check observed IDs locally
and cannot certify uninstrumented runs.

## Qwen3-Omni 30B prefix reuse

**The strict cold versus warm check failed.** Atomic `papca04` on M3
ran A (Python) and E (native payload and transport) in streaming and
full mode. All four processes exited 0. The strict verifier and allocation
returned 2. A separate, predefined check comparing A and E at corresponding
positions returned 0.

- The cold request restored 0 of 78 positions. Each warm request restored
  64 and computed 14. Restored rows matched byte for byte. E recorded
  native [overlays](../../../../tests/worker/test_rust_prefix_overlay.py)
  and installations without observed errors.
- The fresh layer 24 suffix changed between cold and warm requests in both
  arms **before** overlay. In full mode the first installed `accept` tensor
  differed in both prompt and generated portions. The first streaming
  handoff exposed only the embedding. The cause remains open.
- All six A/E pairs matched on observed publication, first Talker
  installation, token history, text and PCM hashes. Each produced
  122,325 samples. Streaming and full audio hashes differed.

The first observer (`papca01` at `0293ccf6`) failed on a CPU token buffer
before completing a request. Atomic `papca02` at `a3d6d49f`, locked
`papcl01` at `5eb191c7` and M2's `papca03` and `papcl02` (atomic and
locked respectively) also returned 2 on the strict check despite agreement
by position. Only the atomic prefix probe ran on M3.

## BAGEL-7B-MoT KV delivery

On M2, `bagelw01` stopped after Python control A1. It produced an image
and both transfers passed, but the verifier returned 1. A 9-byte sender
visibility marker remained. A2 and E never ran. The separate A1 trace
`bagelt01` also returned 1. AR and base shutdown returned with the sender
still open. The diffusion receiver encountered `SystemExit` and its
destructor removed its own marker. **The receiver interruption remains
unresolved.** Both residual sender markers required separate verified
cleanup.

On M3, `bagelw02` used snapshot `5019f57d168e5816e8f3f701b17cc816bb7cf24b`.
A1, A2 and E ran sequentially at TP1 with a fixed prompt, seed 52 and
ten steps. Each produced a 1024 × 1024 RGB image.
For each arm the main and `cfg_text` installations matched their own
source K/V bytes and metadata. E recorded two sends, two claims, two
decodes and no tracked Python KV calls. Sender leases fell from two to
zero after release with no pending retirements. All seven tracked names
per arm were absent after exit. The check cannot identify the last
cleaner or infer how children exited.

A2 and E matched on both KV digests, RGB pixels and PNG bytes. A1
differed from A2 on all four. This one prompt gives no general fidelity
guarantee or evidence for image conditioning.

## Qwen3-TTS 0.6B CustomVoice decoder input

On M2, the first preflight (`ttspr1`) failed on a source symlink before
model work. The corrected preflight (`ttspr2`) passed. On M3, `ttscode02`
failed during the first warm request in D (Rust transport). A and E never
started. The observer recorded one error for missing, mismatched or
indistinguishable inputs. It saved no operands, so the cause remains open.

With a revised observer and fresh preflight, `ttscode03` used full atomic SHM
with model revision `85e237c12c027371202489a0ec509ded67b5e4b5`. D, A and E
each ran 19 unique requests. For all 57, the decoder selected a view
of the installed `codes.audio`. The scheduled input held the same values
in separate storage. Each request had 1,008 code IDs and 120,960 samples
at 24 kHz. No empty terminal was selected. Reconstructing the missing
[v203 report](../tts/results.py) from journals reproduced the saved code
summary byte for byte.

E counters started at zero. The final sample **covers all 19 requests**,
including nine warm-ups. It recorded 1,216 sender snapshot rows in 322
calls, 19 pops and 19 installations with zero observed callback errors.
The check covers receiver installation through decoder selection.
Sender-to-receiver value equality remains unverified.

C1 and C8 cap concurrency at one and eight requests. Each comparison
counts exact code matches / PCM matches at corresponding positions.

| Phase | Pairs | A vs D | A vs E | D vs E |
|---|---:|---:|---:|---:|
| Single warm-up | 1 | 1 / 1 | 1 / 1 | 1 / 1 |
| C8 warm-up | 8 | 0 / 0 | 0 / 0 | 8 / 1 |
| C1 | 2 | 2 / 2 | 2 / 2 | 2 / 2 |
| C8 | 8 | 8 / 8 | 0 / 0 | 0 / 0 |

E's C8 code values differed from both controls. D and E matched all
eight warm-up code sequences but only one waveform. No cause was
established. Connector scans were clear. Failed RPC directory removal
left six sockets in `ttscode02` and 18 in `ttscode03`. Separate checks
verified and removed them.

## Earlier measurements

Both series below used `fb8a10cc2cbb610137756ff2db717d9ac305497c`
with extension SHA-256
`e542eb9fcc8a32a36a0c54be202c48a02de4ffe6206090eb64e29bdd61d93c9d`.
The comparison uses the [original plan](experiment-plan.md).
No earlier launch enters the M3 estimates.

**Streaming TTS.** `tts06s1` ran the [CustomVoice harness](../tts/README.md)
on one L20X at 0.6B with atomic SHM. Three proofs, two Python controls and
six A/D/E blocks made 23 launches. Each timed launch ran eight C1 and
32 C8 requests after warm-up. Median C8 occupancy was about 7.995 in
each arm. The primary was the p99 gap between audio chunks.

| C8 comparison | Paired change [95% interval] | Equal PCM hashes |
|---|---:|---:|
| E/A | −0.64% [−6.97, +6.13] | 47/192 |
| D/A | −0.50% [−4.54, +3.72] | 40/192 |
| E/D | −0.14% [−5.77, +5.82] | 55/192 |

All intervals include zero. All three estimates were smaller in magnitude
than the Python control drift from 990.72 to 976.59 ms (−1.43%). The
controls matched on 6/32 C8 waveforms. Each timed pair matched on 48/48
C1 waveforms. No sensitivity injection was planned. All 23 connector
scans were clear. A separate post-run cleanup removed 138 verified idle
RPC sockets. A full-mode queue request was withdrawn before allocation
and produced no measurements.

**Isolated replay.** `isofinal01` validated all 1,600 cases and 2,042,900
packets on the shared host. Mean ready time changed by −41.75% and
−49.06% for E/A on the two atomic streaming edges. The 1 MiB width-16
prebuilt control took 43.47% longer with atomic SHM and 39.34% longer
with locked SHM. This ten-block replay had no separate A/A drift control.

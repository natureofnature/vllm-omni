# Synchronous KV cache transfer on one host

Run `kvhost02` measured one outstanding request at a time with tensor
parallelism set to one. A (`python`) used the [Python manager](../../../../vllm_omni/distributed/omni_connectors/kv_transfer_manager.py)
and E used the [opt-in Rust session](../../../../rust/crates/omni-connector-py/src/kv/session/fetch.rs)
through `rust_full`. Both sent the same CPU data through shared memory (SHM).

**Polling can dominate this comparison.** On a miss, A sleeps for 10 ms
initially and backs off to 500 ms. E starts at 1 ms and caps at 20 ms.
The roughly 9 ms difference between paired launch medians is consistent
with that first wait. No miss was forced. The records cannot tell how
often the first poll missed. The replay cannot isolate a language effect,
estimate SHM bandwidth, rank layouts or predict model latency.

| SHM | E/A elapsed | Change | Pointwise 95% CI for change | A CPU (µs) | E CPU (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Locked | 0.132709 | -86.73% | [-86.77%, -86.69%] | 983.521 | 861.611 |
| Atomic | 0.132067 | -86.79% | [-86.82%, -86.77%] | 962.725 | 864.705 |

After READY, the sender starts its monotonic clock just before GO and
stops after its API returns and it receives ACK. Elapsed time includes
that control exchange and any polling.
**The sender's post-ACK sweep counts toward CPU only.** A checks for absent keys
and E checks for absent or replaced inodes. CPU above is the descriptive
mean of sender plus receiver process time per transfer through the
SETTLED control message.

The shared host had a peak one-minute load average of 19.6 across 178
samples. SMT siblings were unreserved. There was no load cutoff or
independent drift control. The intervals capture variation across these
six pairs per layout and cannot account for systematic host drift.

## Matched launches

Each row pairs two fresh launches. EA means E ran first. Times below
are in microseconds. Elapsed columns give the median of 100 observations
per launch. The last four columns give mean CPU time per transfer.
The [pair data](kv.csv) preserve the unrounded nanosecond values and ratios.

| SHM | Pair | Order | A elapsed | E elapsed | E/A | A sender | A receiver | E sender | E receiver |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Locked | 1 | EA | 10389.537 | 1378.500 | 0.132682 | 637.739 | 342.680 | 533.207 | 327.698 |
| Locked | 2 | AE | 10397.729 | 1377.820 | 0.132512 | 663.419 | 349.473 | 537.638 | 329.035 |
| Locked | 3 | AE | 10382.531 | 1374.202 | 0.132357 | 655.991 | 336.420 | 543.658 | 322.671 |
| Locked | 4 | EA | 10379.477 | 1383.204 | 0.133263 | 638.701 | 335.361 | 528.125 | 331.433 |
| Locked | 5 | AE | 10376.559 | 1380.631 | 0.133053 | 633.808 | 325.940 | 542.152 | 332.814 |
| Locked | 6 | EA | 10383.785 | 1374.715 | 0.132390 | 646.450 | 335.144 | 516.273 | 324.965 |
| Atomic | 1 | EA | 10368.738 | 1369.334 | 0.132064 | 640.842 | 320.075 | 561.261 | 317.767 |
| Atomic | 2 | AE | 10369.797 | 1368.836 | 0.132002 | 653.966 | 324.362 | 540.445 | 319.180 |
| Atomic | 3 | AE | 10363.868 | 1368.959 | 0.132090 | 640.934 | 312.701 | 532.973 | 318.865 |
| Atomic | 4 | EA | 10377.699 | 1370.516 | 0.132064 | 644.232 | 336.712 | 546.049 | 318.424 |
| Atomic | 5 | EA | 10359.373 | 1371.918 | 0.132433 | 634.893 | 308.969 | 554.159 | 325.967 |
| Atomic | 6 | AE | 10367.292 | 1365.926 | 0.131753 | 633.364 | 325.297 | 538.162 | 314.977 |

For each layout, take the natural log of the six E/A ratios of launch
medians. Exponentiate their mean and its two-sided 95% t interval
with five degrees of freedom. Convert each ratio to a percentage with
`100 × (ratio − 1)`. The intervals are pointwise, without a multiple
comparison adjustment. The 2,400 timed transfers were nested within
24 launches. Each pair has equal weight.

## Workload and delivery checks

- One `Random(42)` stream shuffled a fresh list of three AE and three EA
  pairs for locked SHM, then atomic SHM. Each launch used a new scope,
  one sender on CPU 18 and one receiver on CPU 19. Each used one PyTorch
  intra-op thread and one inter-op thread. A wire check and 20 warm-ups
  preceded the 100 timed transfers.
- The fixture used two BF16 layers with key and value tensors of shape
  `[8, 16, 8, 128]`. It gathered blocks `[7, 0, 6, 2]` for 59 tokens.
  The wire check compared the 483,780-byte SHM file and the 483,775-byte
  claimed packet against independently constructed bytes. A second
  claim had to miss.
- The receiver prepared a request and signalled readiness. On GO it
  called `receive_multi_kv_cache` and required success and attachment
  to both the request and sampling parameters before ACK. Only control
  messages used the socket. Every warm-up and timed transfer passed
  metadata, order, dtype, device, shape and digest checks for four
  `[59, 8, 128]` CPU tensors totalling 483,328 bytes.
- Both readers unlinked and closed the SHM file before attachment.
  Dropping the request can release local decoded bytes in A or owned
  tensor storage in E. Neither retains an SHM lease. Digest checks,
  request release and process teardown fall outside both clocks.
  The final scan found no matching SHM names in 24 scopes and none
  of the 48 recorded worker processes still running.

This test covers synchronous CPU attachment. It excludes model compute,
prefetch, classifier-free guidance, distributed collectives, registered
remote memory and device copies. See [connector validation](validation.md)
for separate model and device checks.

## Run history and provenance

The earlier `kvhost01` series was void. Two empty scratch directories
created by the launch environment failed the file inventory check.
No timings from that attempt were inspected or pooled. The `kvreplay4`
kit changed only the `kvreplay3` launcher and its checksum. After the
observer stopped and both checksum checks passed, it verified that
both directories were real and empty before removing them. The timed
path and strict verifier were unchanged. `kvhost02` ran a fresh series.

Revision `2d0f29c40f180bcc8737015b696c80febc024147` used the
[unchanged release extension](shm.md#reproduce-the-design) built at
`293dfa7c758655ef48d9e45ebfb690e05af05cfc`. The workers used Python
3.12.13 and PyTorch 2.14.0+cu130 on CPU. The `env4k2` environment
receipts matched before and after the run. All 85 measurement files
matched the archived bytes, and the 84 recorded checksums verified.
Seven files in the separate environment archive had mode `0664` and
local copies at `0600`. Their contents matched. The table below pins
the private inputs and records and the published comparison.

| Artifact | SHA-256 |
| --- | --- |
| `kvreplay4` manifest | `541ad75d10fc6a1b90f2a848e202a83ca4a288e9bf8a06972852241ae9f5462c` |
| `env4k2` manifest | `c1cf7aa2cc8d16d28378377b90b1fc5f373a443adcbe85a4b58e09ab96d3a66d` |
| Measurement archive | `a4b313674b9cc42fe65718dab600416b3cde9b7f211dd787b6509ddbed18452d` |
| Environment archive | `d934e7ebd302fb5c5b44e5c9f6d0dcf0cf044a95993705c283b9b408b949eabc` |
| `records.sha256` | `a77a2780c99dc520f68652917401e8d9c90ca40b2aec337e26f2850b32b46d57` |
| `summary.json` | `4e472bee809defb71f9223f34ada10498bedc09f8875ac87c492c41e7e08f931` |
| [Pair table](kv.csv) | `6ed886787c40cdb69e32358bae2ca416d7f2dbf55e38b9b8201e73e44ba6ff41` |

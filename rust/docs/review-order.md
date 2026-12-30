# Reviewing the Rust connector changes

The [measured source](https://github.com/natureofnature/vllm-omni/tree/fb8a10cc2cbb610137756ff2db717d9ac305497c) includes 93 commits on the fork after
[`e8e6c1ddff`](https://github.com/natureofnature/vllm-omni/commit/e8e6c1ddff5a16315bfd924283ffa7b0e0d3e6a8).
Each link in the first column compares the end of a phase with its starting point.
The short hash identifies the original tested commit at the end of that range.
These ten groups are a reading order. Check out the original commits to reproduce tests.

## Implementation sequence

| Phase | End commit | Commits | Main change | Passed | Skipped | Deselected |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| [1](https://github.com/natureofnature/vllm-omni/compare/e8e6c1ddff5a16315bfd924283ffa7b0e0d3e6a8...b86343837348cab9d5d8f9813ac8636295c0cfa5) | [`b863438373`](https://github.com/natureofnature/vllm-omni/commit/b86343837348cab9d5d8f9813ac8636295c0cfa5) | 10 | Python reference, SHM runtime and controls | 17 | 0 | 0 |
| [2](https://github.com/natureofnature/vllm-omni/compare/b86343837348cab9d5d8f9813ac8636295c0cfa5...2965f4bcce5b6c0744b5931d58a3dee3112357ff) | [`2965f4bcce`](https://github.com/natureofnature/vllm-omni/commit/2965f4bcce5b6c0744b5931d58a3dee3112357ff) | 8 | Payload codec, producer, receiver and worker handoff | 617 | 0 | 0 |
| [3](https://github.com/natureofnature/vllm-omni/compare/2965f4bcce5b6c0744b5931d58a3dee3112357ff...86958acf9659efcd53e1ad2baabd9971370e10ec) | [`86958acf96`](https://github.com/natureofnature/vllm-omni/commit/86958acf9659efcd53e1ad2baabd9971370e10ec) | 8 | Stores, ordered transport, KV planning and comparison tools | 897 | 4 | 0 |
| [4](https://github.com/natureofnature/vllm-omni/compare/86958acf9659efcd53e1ad2baabd9971370e10ec...525146607ae46cf73eb53a65b12269d07cc6bd46) | [`525146607a`](https://github.com/natureofnature/vllm-omni/commit/525146607ae46cf73eb53a65b12269d07cc6bd46) | 12 | Speech policies, prompt bridges, KV sessions and transfer claims | 677 | 0 | 0 |
| [5](https://github.com/natureofnature/vllm-omni/compare/525146607ae46cf73eb53a65b12269d07cc6bd46...b28dfd2b70fe477669c1a1ff10a85c157eb84ea5) | [`b28dfd2b70`](https://github.com/natureofnature/vllm-omni/commit/b28dfd2b70fe477669c1a1ff10a85c157eb84ea5) | 7 | Packed row snapshots, NIXL transfers and route selection | 2,156 | 11 | 4 |
| [6](https://github.com/natureofnature/vllm-omni/compare/b28dfd2b70fe477669c1a1ff10a85c157eb84ea5...6e45e4f325d29dfea9fbe67e1567f135b72a6698) | [`6e45e4f325`](https://github.com/natureofnature/vllm-omni/commit/6e45e4f325d29dfea9fbe67e1567f135b72a6698) | 15 | Diffusion handoffs, stateful speech and paired host transfers | 1,331 | 0 | 0 |
| [7](https://github.com/natureofnature/vllm-omni/compare/6e45e4f325d29dfea9fbe67e1567f135b72a6698...3792a2cd3e98d767904fb17d3a55562fb3949d39) | [`3792a2cd3e`](https://github.com/natureofnature/vllm-omni/commit/3792a2cd3e98d767904fb17d3a55562fb3949d39) | 11 | Ordered CPU transfers, prompt validation and streaming progress | 2,502 | 3 | 1 |
| [8](https://github.com/natureofnature/vllm-omni/compare/3792a2cd3e98d767904fb17d3a55562fb3949d39...b5ce40331004dd7a9a4d78e3fa144f6f50d87e19) | [`b5ce403310`](https://github.com/natureofnature/vllm-omni/commit/b5ce40331004dd7a9a4d78e3fa144f6f50d87e19) | 7 | Registered reads, cache admission and replica routing | 211 | 0 | 0 |
| [9](https://github.com/natureofnature/vllm-omni/compare/b5ce40331004dd7a9a4d78e3fa144f6f50d87e19...b6b37937da2adec8d9226ed5569a690d17faa18d) | [`b6b37937da`](https://github.com/natureofnature/vllm-omni/commit/b6b37937da2adec8d9226ed5569a690d17faa18d) | 10 | Mixed stage topology, supervised workers and paired cache ranks | 993 | 0 | 0 |
| [10](https://github.com/natureofnature/vllm-omni/compare/b6b37937da2adec8d9226ed5569a690d17faa18d...fb8a10cc2cbb610137756ff2db717d9ac305497c) | [`fb8a10cc2c`](https://github.com/natureofnature/vllm-omni/commit/fb8a10cc2cbb610137756ff2db717d9ac305497c) | 5 | Final request ownership, controller accounting and bounded Store cache | 522 | 1 | 0 |

Counts are from the focused pytest runs at the end of each phase. The suites
overlap and change as the implementation grows. For example, the first row
covers the measurement analyzer. See the [validation notes](validation.md)
for the combined regression run, device checks and exceptions.

## Where to start

- For one request, read the [worker guide](../README.md), then phases 1, 2, 7 and 10.
  Follow the snapshot through serialization, publication, receive credit and model input.
- For custom speech and diffusion pipelines, start with phases 4 to 6 and
  consult the [profile list](checked-profiles.csv). Check the input transform
  and any independent KV or worker edges.
- For device and store deployments, see the [provider matrix](provider-matrix.md)
  and phases 3, 5, 8, 9 and 10. Pay particular attention to the difference
  between registration, completion and safe buffer reuse.
- For performance work, use the [experiment plan](../../benchmarks/distributed/omni_connectors/results/experiment-plan.md)
  and the final source above. The earlier studies at phases 1 and 3 used different builds.

## Inspect the original ranges

Run this from the fork with the branch history available locally. This example
compares the snapshot and codec work in phase 2.

```sh
start=b86343837348cab9d5d8f9813ac8636295c0cfa5
end=2965f4bcce5b6c0744b5931d58a3dee3112357ff
git log --reverse --oneline "$start..$end"
git diff --stat "$start" "$end"
git diff "$start" "$end" -- rust/crates/omni-connector-py/src
```

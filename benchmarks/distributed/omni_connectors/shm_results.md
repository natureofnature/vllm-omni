# SHM transport results

The full Rust runtime had the lowest single-stream p99 for 4 KiB tensors in both modes. At 1 MiB and 16 streams it had the highest p99 and the lowest throughput. These results support keeping Python as the default.

## What changed with load

- With no synthetic load, one atomic 4 KiB stream reached the scheduler sink in 168.84 µs at p99 with Rust (D), 206.66 µs with batched Python (B) and 240.61 µs with the native helper (C). The D median p99 was 18.3% below B.
- At width 16 with the same payload and mode, D delivered 9,225 chunks/s and C delivered 9,140. D used 26.5% more CPU per chunk than C. With the Python pulse enabled, D recorded 2,098 µs p99 and C recorded 2,000 µs.
- At 1 MiB and width 16, atomic D reached 37.66 ms p99 compared with 16.91 ms for corrected Python (A). D throughput fell 45.7% and CPU per chunk rose 58.2% relative to A. In locked mode, D reached 37.21 ms compared with A's 17.65 ms, with 44.0% lower throughput and 54.0% more CPU per chunk.

These are ratios of block medians. The measurements do not identify the cause of the large-payload regression. Profiling the sender and receiver under this load is needed to attribute it. No model or GPU inference ran inside this benchmark. It cannot establish a change to the inter-chunk audio gap for a real model.

## Setup

The measured source commit was `c9a28ab3fac1f8f77b68d782c43a0d7d459ba4d5`, tree `4b196fc64f07f5332fc9d8e39f47be4235c828b0`. The [benchmark runner](shm_transport.py) was supplied separately with SHA-256 `79787a9ca5c508524122f561810edd213f65726150fecf63624575aeeb3f535e`.

The machine had two Intel Xeon Platinum 8480C sockets. The sender used logical CPU 18 and the receiver used 19 on the same NUMA node. Other CPU tests and GPU workloads ran on the server with different CPU affinities. Shared resources and scheduling noise could affect timing.

[A–D definitions and build instructions](shm_transport.md) cover the four arms. A is corrected Python, B uses Python batching, C adds the stateless native helper, and D runs the Rust transport. Each arm ran once per cell in each of five randomized blocks. Each cell starts a fresh deployment within the same pair of spawned processes. One wave carries a chunk for every stream. The next wave starts after the receiver verifies all chunks and acknowledges the wave over a separate pipe.

## Reading the measurements

Each entry is the median across five blocks. Times are per-chunk nearest-rank p50 and p99 within each block, from entering the sender cohort to receiver scheduler notification. Width is the stream count. The tensor column excludes serialization overhead. The representative encoded fixtures contained 4,234, 65,676 and 1,048,718 bytes respectively.

The throughput and CPU columns include sender payload construction, receiver validation and control traffic. CPU sums user and system time in both endpoints. The last column subtracts only measured CPU time in synthetic pulse loops, per run and before aggregation. Scheduling, cache effects, thread wakeups and contention remain. Neither CPU column isolates GIL wait. The two load settings use different numbers of waves. With 100 single-stream waves, p99 is the second-largest observation in a block and especially sensitive to noise.

The same pulse target produced uneven load across arms. For 4 KiB atomic transfers at width 16, the median pulse CPU fractions on the sender and receiver respectively were 9.6% and 9.6% for A, 17.8% and 14.1% for B, 17.4% and 12.8% for C, and 16.8% and 14.3% for D. Treat the loaded results as a sensitivity check. The arms did not run at matched interpreter load.

Separate codec timings use 100 calls after ten warm-ups. They run outside the wave measurements after the pulse threads stop. Do not subtract those timings from parallel transfer latency.

## Reproduce

Use the measured source for the module build and the linked benchmark scripts for the test. Set `bench` to the directory containing both scripts. The following commands use the original CPU IDs and default shuffle seed 42.

```bash
taskset -c 18-19 python "$bench/shm_transport.py" --output std.json \
    --cores 18 19 --timeout 3600 --waves 200 --warmup 20 --blocks 5
taskset -c 18-19 python "$bench/shm_transport.py" --output busy.json \
    --cores 18 19 --timeout 3600 --waves 100 --warmup 10 --blocks 5 \
    --busy-us 200 --sizes 4096 65536
python "$bench/summarize_shm_transport.py" std.json busy.json > tables.md
```

The [summary script](summarize_shm_transport.py) also accepts gzip-compressed reports. It recomputes nearest-rank percentiles from the raw timestamps and checks that the endpoints agree on the fixture digest. The tables below were generated with that script.

## No synthetic load

240 runs in 5 blocks with 200 measured waves per run. The receiver validated 408,000 chunks.

Linux `5.10.134-16.103.al8.x86_64`, Python 3.12.13, torch 2.14.0+cu130, vLLM 0.36.0.

Uncompressed JSON SHA-256 `a641e94e64d6f164a38fb4140e61054edea04ed915e318b8928f660785dd3ac1`

Extension SHA-256 `9833284887a7c212cd7736afc405fe768f207cab6196e3f8199b9433aaea7a27`

| Mode | Tensor bytes | Width | Arm | p50 µs | p99 µs | Chunks/s | CPU µs/chunk | CPU less pulses µs/chunk |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| atomic | 4096 | 1 | A | 187.16 | 264.41 | 3983.57 | 267.01 | 267.01 |
| atomic | 4096 | 1 | B | 173.25 | 206.66 | 4326.44 | 245.91 | 245.91 |
| atomic | 4096 | 1 | C | 168.86 | 240.61 | 4286.37 | 247.49 | 247.49 |
| atomic | 4096 | 1 | D | 115.00 | 168.84 | 5762.97 | 201.91 | 201.91 |
| atomic | 4096 | 16 | A | 1259.55 | 2193.58 | 7739.44 | 212.73 | 212.73 |
| atomic | 4096 | 16 | B | 1498.71 | 2272.79 | 8595.14 | 117.90 | 117.90 |
| atomic | 4096 | 16 | C | 1354.38 | 1836.79 | 9139.58 | 109.69 | 109.69 |
| atomic | 4096 | 16 | D | 1047.89 | 1704.45 | 9224.69 | 138.79 | 138.79 |
| atomic | 65536 | 1 | A | 226.56 | 323.12 | 3042.15 | 344.00 | 344.00 |
| atomic | 65536 | 1 | B | 219.68 | 296.20 | 3052.17 | 342.00 | 342.00 |
| atomic | 65536 | 1 | C | 218.78 | 352.61 | 3119.70 | 330.28 | 330.28 |
| atomic | 65536 | 1 | D | 160.90 | 230.00 | 3744.69 | 288.22 | 288.22 |
| atomic | 65536 | 16 | A | 1433.94 | 2424.57 | 5213.71 | 296.64 | 296.64 |
| atomic | 65536 | 16 | B | 2263.91 | 3000.76 | 4722.46 | 207.14 | 207.14 |
| atomic | 65536 | 16 | C | 2291.26 | 3049.00 | 4855.50 | 207.50 | 207.50 |
| atomic | 65536 | 16 | D | 1682.58 | 3027.82 | 5209.73 | 242.54 | 242.54 |
| atomic | 1048576 | 1 | A | 1153.25 | 1479.36 | 525.56 | 1925.10 | 1925.10 |
| atomic | 1048576 | 1 | B | 1079.99 | 1399.36 | 540.24 | 1872.05 | 1872.05 |
| atomic | 1048576 | 1 | C | 1208.80 | 1596.97 | 504.96 | 1998.25 | 1998.25 |
| atomic | 1048576 | 1 | D | 1180.71 | 1626.86 | 515.77 | 1965.04 | 1965.04 |
| atomic | 1048576 | 16 | A | 13658.96 | 16908.38 | 630.90 | 2095.26 | 2095.26 |
| atomic | 1048576 | 16 | B | 18505.11 | 21824.96 | 528.52 | 2024.58 | 2024.58 |
| atomic | 1048576 | 16 | C | 20808.28 | 29001.10 | 495.77 | 2328.03 | 2328.03 |
| atomic | 1048576 | 16 | D | 29753.28 | 37662.74 | 342.74 | 3315.23 | 3315.23 |
| locked | 4096 | 1 | A | 197.59 | 292.96 | 3787.54 | 279.49 | 279.49 |
| locked | 4096 | 1 | B | 189.55 | 243.60 | 3979.80 | 263.93 | 263.93 |
| locked | 4096 | 1 | C | 175.33 | 219.83 | 4262.08 | 248.02 | 248.02 |
| locked | 4096 | 1 | D | 123.95 | 179.04 | 5488.99 | 208.79 | 208.79 |
| locked | 4096 | 16 | A | 1410.21 | 2018.61 | 6980.28 | 231.97 | 231.97 |
| locked | 4096 | 16 | B | 1754.87 | 2614.46 | 7309.73 | 137.17 | 137.17 |
| locked | 4096 | 16 | C | 1458.45 | 2021.28 | 8460.56 | 118.28 | 118.28 |
| locked | 4096 | 16 | D | 1138.08 | 2006.63 | 8618.21 | 151.09 | 151.09 |
| locked | 65536 | 1 | A | 250.27 | 352.03 | 2827.32 | 368.95 | 368.95 |
| locked | 65536 | 1 | B | 238.25 | 321.58 | 2888.42 | 359.79 | 359.79 |
| locked | 65536 | 1 | C | 226.48 | 378.85 | 3048.20 | 340.00 | 340.00 |
| locked | 65536 | 1 | D | 172.60 | 290.97 | 3555.31 | 300.54 | 300.54 |
| locked | 65536 | 16 | A | 1635.52 | 2660.45 | 4884.04 | 317.13 | 317.13 |
| locked | 65536 | 16 | B | 2545.10 | 3252.03 | 4502.16 | 222.82 | 222.82 |
| locked | 65536 | 16 | C | 2381.46 | 3176.25 | 4679.47 | 213.36 | 213.36 |
| locked | 65536 | 16 | D | 1743.97 | 3080.30 | 5132.54 | 247.49 | 247.49 |
| locked | 1048576 | 1 | A | 1143.97 | 1483.26 | 524.22 | 1924.59 | 1924.59 |
| locked | 1048576 | 1 | B | 1135.47 | 1404.09 | 531.50 | 1895.72 | 1895.72 |
| locked | 1048576 | 1 | C | 1152.62 | 1486.02 | 528.74 | 1912.08 | 1912.08 |
| locked | 1048576 | 1 | D | 1196.60 | 1441.34 | 516.56 | 1961.57 | 1961.57 |
| locked | 1048576 | 16 | A | 14041.24 | 17653.67 | 621.03 | 2143.95 | 2143.95 |
| locked | 1048576 | 16 | B | 18065.66 | 20415.99 | 539.29 | 1967.24 | 1967.24 |
| locked | 1048576 | 16 | C | 21114.76 | 28491.88 | 490.24 | 2393.46 | 2393.46 |
| locked | 1048576 | 16 | D | 29109.74 | 37208.29 | 347.62 | 3300.90 | 3300.90 |

### Codec timing

| Tensor bytes | `serialize` p50 / p99 µs | `serialize_into` p50 / p99 µs | `deserialize` p50 / p99 µs |
| ---: | ---: | ---: | ---: |
| 4096 | 5.918 / 6.261 | 5.814 / 5.983 | 9.020 / 9.693 |
| 65536 | 7.493 / 7.694 | 7.302 / 11.499 | 12.054 / 13.077 |
| 1048576 | 54.957 / 62.247 | 54.187 / 64.723 | 126.107 / 148.875 |

## Python pulse target of 200 µs per millisecond

160 runs in 5 blocks with 100 measured waves per run. The receiver validated 136,000 chunks.

Linux `5.10.134-16.103.al8.x86_64`, Python 3.12.13, torch 2.14.0+cu130, vLLM 0.36.0.

Uncompressed JSON SHA-256 `248ae91cfd7638f6ff43d6cdde0e2e65fa4ff61c320dfbd4bf837c7674ffe7b5`

Extension SHA-256 `9833284887a7c212cd7736afc405fe768f207cab6196e3f8199b9433aaea7a27`

Median pulse CPU as a fraction of elapsed time was 17.6% on send and 16.3% on receive.

| Mode | Tensor bytes | Width | Arm | p50 µs | p99 µs | Chunks/s | CPU µs/chunk | CPU less pulses µs/chunk |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| atomic | 4096 | 1 | A | 191.29 | 300.00 | 3617.57 | 369.39 | 269.07 |
| atomic | 4096 | 1 | B | 187.59 | 385.36 | 3489.07 | 367.00 | 262.67 |
| atomic | 4096 | 1 | C | 172.98 | 399.95 | 3397.16 | 369.99 | 261.71 |
| atomic | 4096 | 1 | D | 120.47 | 224.93 | 4669.42 | 292.29 | 212.08 |
| atomic | 4096 | 16 | A | 1254.04 | 2071.03 | 7547.08 | 243.63 | 218.28 |
| atomic | 4096 | 16 | B | 1722.99 | 2273.55 | 7197.01 | 169.38 | 124.88 |
| atomic | 4096 | 16 | C | 1440.88 | 2000.19 | 7864.36 | 153.99 | 115.51 |
| atomic | 4096 | 16 | D | 1229.68 | 2097.65 | 7905.46 | 183.40 | 144.15 |
| atomic | 65536 | 1 | A | 251.11 | 340.22 | 2742.91 | 492.70 | 358.26 |
| atomic | 65536 | 1 | B | 234.17 | 347.30 | 2820.01 | 473.30 | 339.71 |
| atomic | 65536 | 1 | C | 247.81 | 481.37 | 2618.73 | 510.34 | 371.96 |
| atomic | 65536 | 1 | D | 189.72 | 372.57 | 2766.64 | 452.45 | 318.09 |
| atomic | 65536 | 16 | A | 1623.44 | 2527.68 | 4866.62 | 339.94 | 301.33 |
| atomic | 65536 | 16 | B | 2358.46 | 3245.27 | 4463.93 | 277.69 | 213.40 |
| atomic | 65536 | 16 | C | 2430.66 | 3163.76 | 4367.35 | 283.65 | 216.34 |
| atomic | 65536 | 16 | D | 2115.09 | 3143.33 | 4651.78 | 306.87 | 243.94 |
| locked | 4096 | 1 | A | 202.79 | 412.63 | 3256.75 | 393.25 | 280.96 |
| locked | 4096 | 1 | B | 196.38 | 378.13 | 3151.33 | 400.56 | 279.92 |
| locked | 4096 | 1 | C | 183.23 | 385.78 | 3291.13 | 368.07 | 263.77 |
| locked | 4096 | 1 | D | 137.21 | 323.05 | 3712.91 | 326.57 | 224.33 |
| locked | 4096 | 16 | A | 1468.77 | 2469.04 | 6928.66 | 261.19 | 234.52 |
| locked | 4096 | 16 | B | 1866.41 | 2495.84 | 6584.96 | 185.53 | 136.90 |
| locked | 4096 | 16 | C | 1542.59 | 2084.10 | 7690.08 | 158.75 | 118.25 |
| locked | 4096 | 16 | D | 1303.49 | 2912.10 | 7421.29 | 193.02 | 150.41 |
| locked | 65536 | 1 | A | 270.04 | 504.44 | 2265.45 | 545.51 | 395.84 |
| locked | 65536 | 1 | B | 251.73 | 393.95 | 2556.15 | 510.64 | 370.26 |
| locked | 65536 | 1 | C | 240.58 | 347.05 | 2779.19 | 480.99 | 346.65 |
| locked | 65536 | 1 | D | 197.94 | 356.74 | 2816.74 | 462.51 | 328.09 |
| locked | 65536 | 16 | A | 1752.33 | 3527.57 | 4481.69 | 371.70 | 330.58 |
| locked | 65536 | 16 | B | 2754.66 | 3469.58 | 4050.26 | 301.23 | 230.95 |
| locked | 65536 | 16 | C | 2650.49 | 4149.07 | 4081.15 | 300.63 | 227.13 |
| locked | 65536 | 16 | D | 2233.72 | 3453.13 | 4453.78 | 318.93 | 255.67 |

### Codec timing under separate calibration

| Tensor bytes | `serialize` p50 / p99 µs | `serialize_into` p50 / p99 µs | `deserialize` p50 / p99 µs |
| ---: | ---: | ---: | ---: |
| 4096 | 6.075 / 6.275 | 5.944 / 6.168 | 8.892 / 9.582 |
| 65536 | 7.630 / 7.831 | 7.450 / 7.771 | 11.994 / 20.606 |

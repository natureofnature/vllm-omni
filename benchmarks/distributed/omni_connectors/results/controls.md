# Shared-memory replay across two revisions

Run `basepair01` compared **the same arm across builds**. A uses the
Python data plane and Python transport. D uses the Python data plane
and Rust transport. Across eight workloads the median change in mean
ready time ranged from −2.099% to +3.414% for A and from −1.961% to
+7.214% for D. Medians varied with the order split and workload. These
figures cannot establish regression, equivalence or drift. They do not
adjust the [five-arm measurements](shm.md).

## Read the comparisons

Each cell gives the median [minimum, maximum] of paired percentage
changes, calculated as `100 × (new / old − 1)` within each block.
Positive values mean more time or CPU. The ranges describe observed
pairs and carry no confidence level. Old first and new first refer to
the order of the two revisions, with six pairs each.

The [CSV](controls.csv) keeps the twelve ratios before percentage
conversion. `old_median` and `new_median` are separate medians in
microseconds. Their quotient need not equal `median_new_over_old`.
Edge 0 connects Thinker to Talker and edge 1 connects Talker to Code2Wav.

## Mean submit-to-ready time

Every twelve-pair range included zero change. The **largest** median
across the eight cases was +3.078% for A with the old build first and
+5.689% with the new build first. For D these maxima were +2.342% and
+10.678%. The maxima can come from different edges or modes.

| Arm | Mode and edge | SHM | All 12 (%) | Old first (%) | New first (%) |
|---|---|---|---:|---:|---:|
| A | Stream 0 | atomic | +1.128 [-8.601, +7.171] | -0.642 [-8.601, +2.401] | +2.132 [-3.283, +7.171] |
| A | Stream 0 | locked | -1.794 [-10.948, +4.829] | -3.559 [-7.225, -0.572] | +2.199 [-10.948, +4.829] |
| A | Stream 1 | atomic | +3.414 [-0.057, +53.122] | +3.078 [+0.659, +4.636] | +3.735 [-0.057, +53.122] |
| A | Stream 1 | locked | +2.730 [-0.865, +11.170] | +0.224 [-0.865, +4.510] | +3.330 [+1.780, +11.170] |
| A | Full 0 | atomic | +1.061 [-5.499, +9.136] | +1.949 [+0.093, +3.576] | -1.094 [-5.499, +9.136] |
| A | Full 0 | locked | -2.099 [-15.424, +20.816] | -3.783 [-12.305, +4.988] | +1.058 [-15.424, +20.816] |
| A | Full 1 | atomic | +2.873 [-17.957, +14.201] | +0.826 [-17.957, +4.772] | +5.689 [-0.608, +14.201] |
| A | Full 1 | locked | +1.588 [-8.209, +12.054] | +1.588 [-0.780, +12.054] | +0.869 [-8.209, +4.526] |
| D | Stream 0 | atomic | +1.332 [-2.903, +7.167] | +1.332 [-2.903, +3.305] | +1.069 [-0.862, +7.167] |
| D | Stream 0 | locked | -1.961 [-11.579, +5.525] | -3.616 [-11.579, +5.525] | -0.659 [-7.730, +4.338] |
| D | Stream 1 | atomic | +2.342 [-3.952, +9.749] | +2.342 [+0.450, +6.541] | +2.826 [-3.952, +9.749] |
| D | Stream 1 | locked | +2.707 [-2.118, +12.575] | +1.754 [-2.118, +6.364] | +2.794 [+1.908, +12.575] |
| D | Full 0 | atomic | +5.922 [-31.044, +45.648] | -0.883 [-31.044, +45.648] | +10.678 [-19.832, +28.368] |
| D | Full 0 | locked | +7.214 [-33.580, +32.320] | -0.400 [-33.580, +25.302] | +8.926 [+6.699, +32.320] |
| D | Full 1 | atomic | +1.739 [-0.841, +15.788] | +1.739 [-0.116, +15.709] | +3.814 [-0.841, +15.788] |
| D | Full 1 | locked | +1.017 [-1.607, +12.341] | +0.391 [-1.607, +12.341] | +1.201 [+0.917, +11.322] |

## Combined process CPU per packet

With the old build first, the largest case medians were +3.516% for A
and +3.264% for D. With the new build first they were +5.001% and
+13.258%. Two cases had twelve positive changes. A's atomic streaming
edge 1 had a minimum of +0.600% and D's atomic full edge 1 had a
minimum of +0.072%. Full mode includes polling.

| Arm | Mode and edge | SHM | All 12 (%) | Old first (%) | New first (%) |
|---|---|---|---:|---:|---:|
| A | Stream 0 | atomic | +1.120 [-3.259, +7.327] | -0.197 [-1.760, +1.993] | +2.182 [-3.259, +7.327] |
| A | Stream 0 | locked | -1.600 [-9.274, +5.413] | -3.059 [-7.762, -0.622] | +1.827 [-9.274, +5.413] |
| A | Stream 1 | atomic | +3.307 [+0.600, +51.469] | +2.961 [+0.600, +3.986] | +3.690 [+1.677, +51.469] |
| A | Stream 1 | locked | +1.985 [-1.117, +10.920] | +0.539 [-1.117, +3.816] | +2.848 [+1.185, +10.920] |
| A | Full 0 | atomic | +0.933 [-4.851, +8.890] | +1.309 [-0.434, +3.226] | -1.353 [-4.851, +8.890] |
| A | Full 0 | locked | -1.955 [-13.949, +19.151] | -3.671 [-11.439, +4.193] | +1.289 [-13.949, +19.151] |
| A | Full 1 | atomic | +3.516 [-4.306, +14.719] | +3.516 [-4.306, +4.638] | +5.001 [-0.631, +14.719] |
| A | Full 1 | locked | +1.284 [-3.723, +9.458] | +0.722 [-1.326, +5.487] | +2.025 [-3.723, +9.458] |
| D | Stream 0 | atomic | +1.249 [-2.435, +8.374] | +1.249 [-2.435, +2.807] | +0.694 [-1.479, +8.374] |
| D | Stream 0 | locked | -0.889 [-11.364, +5.186] | -3.132 [-11.364, +4.869] | -0.224 [-6.083, +5.186] |
| D | Stream 1 | atomic | +2.272 [-2.929, +9.662] | +2.272 [-0.342, +6.031] | +2.371 [-2.929, +9.662] |
| D | Stream 1 | locked | +2.346 [-2.083, +12.981] | +1.516 [-2.083, +5.242] | +2.346 [+0.884, +12.981] |
| D | Full 0 | atomic | +6.193 [-29.587, +42.291] | +0.854 [-29.587, +42.291] | +13.258 [-21.360, +26.107] |
| D | Full 0 | locked | +7.672 [-33.578, +31.022] | +0.740 [-33.578, +26.522] | +8.631 [+6.414, +31.022] |
| D | Full 1 | atomic | +3.916 [+0.072, +16.963] | +2.785 [+1.127, +5.250] | +4.758 [+0.072, +16.963] |
| D | Full 1 | locked | +3.264 [-1.291, +7.867] | +3.264 [+2.215, +7.131] | +3.830 [-1.291, +7.867] |

## What changed

The [replay caller](../qwen3_replay.py#L271-L281) has one changed assignment.
The new version retains the result of `reserve_outputs` on
`item._native_output_admissions` through publication, matching the
[runner](../../../../vllm_omni/worker/omni_model_runner.py#L605-L627).
Both arms include the change. Other benchmark drivers were unchanged.
These comparisons include all source and binary differences between
the two builds. They cannot isolate the cost of that assignment or of
protecting against [late output](../../../../tests/worker/test_late_output_admission.py).

| Build | Revision | Release extension SHA-256 |
|---|---|---|
| Old | `5eb191c7aa00c96545f9fe3921ae69e529193410` | `fa84ccca92b511bc785d617a576b01bd0233754046ba3708bd3a4d602098958c` |
| New | `2d0f29c40f180bcc8737015b696c80febc024147` | `d34ce9de94d8bc11661cee4a72a53916fcc13dcb39b31b9ce75dae3ae6ead6b8` |

The new extension was [built on `293dfa7c` and reused on `2d0f29c4`](shm.md#reproduce-the-design).
The CSV SHA-256 is `9f1bc0ab5c282b03b8ec6c3928fc010b7153d4fe3f9c4ce7ddb5a656f323ce75`.

## Scope and checks

- Twelve blocks used seed 42. Blocks 1, 3, 6, 7, 8 and 12 ran new first.
  Both revisions received `--arms A D` in blocks 3, 4, 6, 9, 10 and 12
  and `--arms D A` otherwise. Each revision order had three AD and
  three DA blocks. The [driver](../shm_pipeline.py) randomized case
  positions identically within each pair. Block 12 ended with the
  old build and `A D`.
- Each of 24 serial launches used a fresh pair of processes pinned to
  CPUs 18 and 19 on socket 0 of a shared host. A host monitor recorded
  159 observations from 0.6683 s before the first launch to 2.5534 s
  after the last. Its longest sampling gap was 2.0027 s. There was no
  load filter or exclusion of slow cases.
- All 384 cases used distinct SHM scopes, with 2,784 timed packets in
  total. Both builds used the same [captures](shm.md#captured-edges).
  Each arm emitted 23 and four packets on the two streaming edges and
  one packet per full edge in each layout. The captures give no reliable
  tail estimate.
- [Timing](../shm_pipeline.md#timing-and-checks) starts with materialized
  host output and includes buffered steps before emission. Streaming
  stops at receiver notification. Full mode stops after polling and input
  materialization. CPU sums both process clocks, including validation
  and acknowledgement, divided by packet count. GPU work, StagePool,
  registration, output capture and ID reuse are outside this check.
- All launches passed. Delivered payload and scheduler metadata digests
  matched for each input and edge. Endpoint reports showed no outstanding
  work. D recorded one acceptance per packet per endpoint and zero
  discarded claims. Timed fallback detection was off and A has no
  independent operation counters.
- The final scan found no matching SHM names in scope. It logged no PIDs,
  so it cannot verify process exit. All 35 measurement files and 14
  check files matched the archived bytes. Local extraction tightened
  permissions on the latter, so only their contents match.

# What the Rust connector checks cover

The [comparison source](https://github.com/natureofnature/vllm-omni/tree/fb8a10cc2cbb610137756ff2db717d9ac305497c)
is `fb8a10cc2cbb610137756ff2db717d9ac305497c`. The test host used the
all-features release build with extension SHA-256
`e542eb9fcc8a32a36a0c54be202c48a02de4ffe6206090eb64e29bdd61d93c9d`.
A local rebuild can differ. Record your own revision, tree and binary digest.

## Which paths exist?

The [profile table](checked-profiles.csv) gives one row per registry key
and requested delivery mode. The 126 keys map to 119 distinct profile
names. The table covers the typed configurations shipped with this source.
A deployment can change the stages, ranks and provider. A successful graph
check still requires a worker check on the intended hardware.

| Selection | Rows | What the graph check established |
| --- | ---: | --- |
| `physical` | 88 | A supported graph with at least one worker or KV transfer |
| `engine_only` | 19 | A supported graph with engine handoffs only |
| `single_stage` | 112 | No cross-stage edge to test |
| `coerced` | 23 | A request for streaming resolved to full mode |
| `unsupported` | 8 | Full mode could not be selected |
| `not_checked` | 2 | The graph requires live diffusion rank reports |

The first two rows account for 107 configurations across 68 keys. The table
lists stage IDs, edge types and selected native functions. In hook columns
`0.builder` means the builder at stage 0. Paths omit the common prefix
`vllm_omni.model_executor.stage_input_processors.` where applicable.
`other_registered` names hooks that exist but are inactive for this row.
`python_boundary` lists Python callbacks such as prompt expansion and
first-frame setup. There are 17 distinct paths in that column.

Of 98 registered native paths, 96 were selected at least once.

- Seven keys have no supported full route in this check. They are
  `arktts`, `breeze`, `fish_omni`, `fish_qwen3_omni`,
  `fish_realtime_duplex`, `fish_realtime_duplex_drama3` and `voxtral_tts`.
- The eighth key, `miso_tts`, has a native `talker2mimi_full_payload`
  implementation. The shared stage configuration requires explicit support
  for non-streaming worker transport and rejects that mode.
- `wan2_2_eg` and `wan2_2_egd` require the diffusion workers to report
  their bindings. The offline check leaves `diffusion_disagg.diffusion_stage_handoff`
  unselected. See the [provider requirements](provider-matrix.md) before deployment.

To regenerate the detailed JSON, follow the [pinned build instructions](../../benchmarks/distributed/omni_connectors/tts/README.md#pin-source-and-extension)
and run the following from the extracted source root with the same interpreter.
The release record binds the Rust files and binary to the revision and tree
markers. Verify the archived Python sources separately.

```sh
python -m benchmarks.distributed.omni_connectors.policy_manifest \
  --require-build --output "$WORK/policy.json"
python - "$WORK/policy.json" <<'PY'
import collections, json, sys
with open(sys.argv[1], encoding="utf-8") as f:
    manifest = json.load(f)
rows = manifest["profiles"]
print(manifest["source"]["revision"], manifest["source"]["build_verified"])
print(collections.Counter(row["selection"] for row in rows))
hooks = [h for r in rows for s in r["stages"] for h in s["hooks"].values()]
for status in ("native", "boundary"):
    entries = [h for h in hooks if h["status"] == status]
    print(status, len({h["path"] for h in entries}), len({h["path"] for h in entries if h["selected"]}))
PY
```

## Regression coverage

The [127-file test list](connector-tests.txt) exercises the connector,
worker, scheduler, client, engine and benchmark code. All three runs below
collected the same 7,329 test IDs and reported three further passing subtests
each. Test counts across these runs overlap.

| Build and environment | Passed | Skipped |
| --- | ---: | ---: |
| Server, all features, GPUs hidden | 7,284 | 45 |
| Local, all features, CPU | 7,284 | 45 |
| Local, default Cargo features, CPU | 6,644 | 685 |

The 45 skips include 25 for Mooncake Transfer Engine, eight for two-device
NIXL, nine for CUDA, two for torchtune and one for missing configuration
files. The additional 640 require the `control-zmq` feature. The tests use
CPU stand-ins where appropriate. See the [provider matrix](provider-matrix.md)
for separate service and hardware checks.

To repeat the CPU selection, save the absolute path to this guide's directory
in `GUIDE_DIR` before entering the pinned source root. Use a fresh Linux test
environment with the project test dependencies and the release extension.
The tests need writable shared memory and local process communication.
The example uses Bash.

```bash
mapfile -t tests < "${GUIDE_DIR:?}/connector-tests.txt"
test "${#tests[@]}" -eq 127
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 python -B -m pytest -q \
  -m "not advanced_model" -o addopts= --tb=short --junit-xml="$WORK/connector.xml" "${tests[@]}"
```

On one NVIDIA L20X, 16 further contract cases passed, including device
leases, CUDA copy streams, reuse of row buffers and model-specific checks.
This set includes CPU cases and seven cases skipped in the runs above.
A separate Qwen2.5-Omni-7B smoke test checked sibling survival and ID reuse
with immediate abort on the default path. A native transfer in flight at
abort remains outside that smoke test.

## Functional checks and limits

- **Model output.** On one L20X, Qwen2.5-Omni-3B ran in full mode over
  atomic SHM. Two Python launches and one `rust_full` launch each ran
  two sequential requests with the same text prompt. Matched by request
  index, text and all 245,760 float32 audio samples per request at 24 kHz agreed.
  The native worker counters showed two sends at the first stage, two
  receives and two sends at the second, and two receives at the last.
  All seven monitored Python fallback counters stayed zero. This graph
  uses explicit input functions. Only serial execution with this prompt
  was checked here. The comparison measures output agreement, without
  assessing speech quality or instruction following.
- **Store services.** Both loopback Store services handled synthetic KV
  inputs through the typed policy paths. See [service versions and conditions](provider-matrix.md#provider-requirements-and-evidence).
- **Multiprocess behavior.** At [the mixed-worker milestone](https://github.com/natureofnature/vllm-omni/commit/190d59d00eefe0ed8d7eb5bbe19cec621062a6d5),
  a four-rank CPU/Gloo fixture exercised the scheduler and executor with
  synthetic model data. The two controls joined cleanly. All five fault
  cases failed the outstanding call. An instrumented repeat tracked 56
  shared-memory names. Owners removed 37 directly. Python's resource
  tracker removed 17 reply queues and two group broadcasts on exit.
  All names were absent after exit. Some failures depended on tracker
  cleanup, so disappearance alone cannot establish clean worker shutdown.

Timing and path checks have different instrumentation. See the
[experiment plan](../../benchmarks/distributed/omni_connectors/results/experiment-plan.md)
before interpreting any throughput or latency result.

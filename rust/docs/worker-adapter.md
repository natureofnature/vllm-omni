# MRv2 Rust SHM worker adapter

This experimental path moves shared-memory transport into one Rust runtime
per stage. The Talker uses that same owner for receiving Thinker embeddings
and publishing codec frames. Python still builds model payloads, runs
OmniSerde, authorizes each exact receive key, and decides when to notify the
scheduler.

## Launch and verify

Use one Linux host, one replica per stage, TP=PP=1, the MRv2 AR and generation
workers, and a non-duplex deployment with a dedicated SharedMemoryConnector.
Every process needs the same shared-memory namespace and extension build.
Build the runtime revision of the [Python extension](native-shm.md#build-and-verify)
and keep its output directory on PYTHONPATH. From the repository root, run
the worker integration tests and then a real three-stage example.

```sh
python -m pytest -q tests/worker/test_rust_connector.py
export VLLM_OMNI_CONNECTOR_BACKEND=rust
python examples/offline_inference/qwen3_omni/end2end_async_chunk.py \
    --model Qwen/Qwen3-Omni-30B-A3B-Instruct \
    --deploy-config vllm_omni/deploy/qwen3_omni_moe.yaml \
    --query-type text --modalities text,audio --num-prompts 2 \
    --max-in-flight 1 --output-dir ./rust-audio
```

Use an installation with the model dependencies and adequate GPU memory for
the selected profile. Check the log for `Confirmed 3 Rust SHM stages` before
admission. Compare the first keys published on stages 0 and 1 to the first
keys claimed on stages 1 and 2. Shutdown reports the number of sends, claims,
discarded reads and admission stalls per endpoint.

For a benchmark, call
`await omni.collective_rpc("get_omni_connector_runtime", stage_ids=[0, 1, 2])`
before warm-up and reject missing or inconsistent worker reports. Each
worker returns its stage ID, active backend, scope and atomic-mode flag.
The default Python engine makes no additional startup RPC.

| Setting | Scope and behavior |
|---|---|
| `VLLM_OMNI_CONNECTOR_BACKEND` | `python` by default. `python_batch` and `rust_helper` keep Python transport control. Only `rust` selects native progress. |
| `async_chunk` | Top-level deployment setting. Use true for streaming and false for the full payload per completed request. |
| `atomic_chunk_shm` | Connector extra. True selects atomic publication. False or absent selects locked SHM. Check platform overrides, as the CUDA model profile enables atomic mode. |
| `wakeup_scope` | Generated once per deployment unless explicitly configured. Use a fresh scope for every restart. |
| `delivery_timeout_s` | Connector extra. One monotonic deadline covers admission, retries and publication. |
| `rust_send_slots` | Connector extra. Defaults to the scheduler's maximum sequence count. A full queue makes the ordered output worker drain earlier results and retry admission. |
| `rust_recv_slots` | Connector extra. Defaults to the larger of 1024 and twice the scheduler's maximum sequence count. Include requests waiting for input and retiring credits. Exhaustion is a configuration error. |

The slot counts cover active operations and completions. They do not limit
unread bytes already published in SHM.

## Ownership and failure handling

- The engine issues fresh wire UUIDs per admission and per sample. A stream
  update keeps its UUID. A CFG companion retains its branch suffix. The runner
  uses the full wire ID and its numeric tag for transport cleanup, so a late
  release cannot remove a subsequent admission of the same logical ID.
- The output worker holds ordered cohorts through publication. On acceptance,
  the native timer owns the deadline. Rust fences an expired or failed stream
  before exposing the decision. Python acknowledges each native result once.
  If a binding call is interrupted, the adapter looks up the operation ID
  before allowing the next submission.
- The event bridge blocks in Rust with the GIL released. A receive credit
  identifies the registration, stream, key and operation. Decode runs outside
  the runner lock. Applying either success or failure revalidates that credit.
  Code2Wav requires model handoff, scheduler drain and release of any active
  generation hold before receiving the next frame.
- An async readiness update or terminal receive error wakes the bound
  scheduler inbox. Full payload success is staged until the model runner
  calls `recv_full_payload_inputs` on the next step. Pending full inputs
  return to the scheduler waiting queue at the end of each pass. This
  preserves the existing group handoff before exposing readiness.

## Rollback

Stop admitting requests on the whole deployment. Let the output workers drain
and inspect the shutdown status on every stage. A quarantined endpoint may
have an unresolved publication. Fail affected requests and stop the old
workers before switching backends. Never replay uncertain transfers.
Unset `VLLM_OMNI_CONNECTOR_BACKEND` or select `python`, choose a fresh
deployment scope and restart all stages together. Rolling one stage over
while its peers are serving is unsupported.

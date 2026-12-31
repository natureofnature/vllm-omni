# Rust connectors for vLLM-Omni

**[Measurement results and limits](../benchmarks/distributed/omni_connectors/results/README.md)**
cover host replay, KV transfer and two-GPU inference.

This fork adds an opt-in Rust data path for transfers between stages.
Python is the default. Use the [worker check](#run-a-worker-check) to
exercise two edges without downloading model weights. For a specific
deployment, check the [provider matrix](docs/provider-matrix.md) and
[model coverage](docs/validation.md). The [review guide](docs/review-order.md)
groups the changes by the original tested source trees.

Use `VLLM_OMNI_CONNECTOR_BACKEND` to select the model runner v2 (MRv2)
worker path **before** launching any stage. This setting also selects
native KV and diffusion adapters in E. The letters below identify
the same choices in the benchmarks.

| Arm | Setting | Payload and receive state | Transport |
| --- | --- | --- | --- |
| A | `python` or unset | Python | Python reference |
| B | `python_batch` | Python | Python batch handoff |
| C | `rust_helper` | Python | Python schedules stateless Rust batch I/O |
| D | `rust` | Python prepares, encodes, authorizes reads and processes results | Rust runtime |
| E | `rust_full` | Rust policies, snapshots, codec, producer, receiver and delivery state | Rust runtime and native providers |

B, C and D require Linux, one tensor rank and one pipeline rank per
stage, and an explicit scoped `SharedMemoryConnector` with `wakeup_scope`.
D requires a single replica per stage and rejects duplex sessions.
The Nemotron example has no D comparison.

`rust_full` names the connector backend. The model forward pass, Torch
kernels, tokenizers, request scheduling and engine control still use the
existing stack. Native code calls Python APIs for model objects, copies,
SDK operations and process groups where required. A model can also have
an engine-only handoff with no worker transport. Verify the route before
counting a measurement as a transfer.

The ordinary connector factory uses `extra.implementation: rust` on a
specific edge. That switch selects a native endpoint. By itself it does
not move the worker's payload preparation or receive logic. The ordered
worker and the ordinary endpoint implement different lifecycles. See
[endpoint selection](docs/native-endpoints.md) before combining settings.

## One streaming request

This is the normal Qwen3-Omni audio path under E, with a dedicated
worker per stage. A destination can park a request before data arrives.
The control path supplies the request identity and the data path supplies
the model input. Both must be ready for the destination to run.

```mermaid
flowchart TB
    Engine["Python engine and schedulers"]
    Engine -->|admitted request and stream| T["Thinker runner"]
    Engine -->|park destination request| RA["Talker receive registration"]
    Engine -->|park destination request| RB["Code2Wav receive registration"]
    RA -->|grant exact receive key| A["Talker endpoint"]
    RB -->|grant exact receive key| B["Code2Wav endpoint"]
    T -->|model output and accepted tokens| P["Rust snapshot and Thinker policy"]
    P -->|embeddings and metadata| S["Rust encoder and stage 0 endpoint"]
    S -->|ordered bytes on edge 0 to 1| A
    A -->|claimed and decoded input| R["Rust Talker receiver"]
    R -->|ready, metadata or failure| Engine
    Engine -->|scheduled request| Talk["Talker runner"]
    R -->|staged input| Talk
    Talk -->|model output and accepted tokens| Q["Rust Talker policy and encoder"]
    Q -->|encoded codec frames and context| A
    A -->|ordered bytes on edge 1 to 2| B
    B -->|claimed and decoded input| C["Rust Code2Wav receiver"]
    C -->|ready, metadata or failure| Engine
    Engine -->|scheduled request| W["Code2Wav runner"]
    C -->|staged input| W
    W -->|waveform| Engine
```

The Talker uses one endpoint for both directions. Registration and
consumption are two operations on the receiver inside that endpoint.
The diagram follows one successful delivery. Send outcomes return to
the producer. Abort and retirement are covered below.

1. The runner calls `reserve_output` before handing a pending model
   output to the materializer. The producer uses snapshots and accepted
   token ranges in publication order. The [Thinker policy](crates/omni-connector-py/src/qwen3/thinker.rs)
   builds prefill or decode data. Packets can carry `embed`, `hidden_states`,
   `ids` and `meta`. A buffered step need not produce a packet.
2. The worker's `register_receivers` passes the request, stream and client
   to the [native endpoint](crates/omni-connector-py/src/endpoint/receive.rs).
   Its receiver supplies a credit for a specific stream, key and deadline.
   Once the runtime claims a packet, decode and validation run before the
   receiver can publish input or report a terminal failure.
3. `get_omni_connector_output` returns scheduler signals and metadata.
   In `rust_full` (E), the runner calls `install_payloads` to merge scheduled rows into
   the model buffer. `pop_local_stage_payload` remains a compatibility
   path for callers taking one request at a time. See the
   [worker handoff guide](docs/connector-handoff.md).
   In full mode `recv_full_payload_inputs` exposes whole-request inputs.
4. On the second edge the [Talker policy](crates/omni-connector-py/src/qwen3/codec.rs)
   buffers acoustic frames. For an emitted window it flattens `codes.audio`
   in codebook order, sets `meta.left_context_size` and carries the end
   flag. Code2Wav uses this context to decode the new audio.

| Step | Input and output | Implementation |
| --- | --- | --- |
| Resolve the deployment | Typed stage graph and connector declarations → compiled route, peer settings and worker attestations | [Topology](../vllm_omni/distributed/omni_connectors/utils/topology.py), [worker adapter](../vllm_omni/worker/rust_full.py), [registry](crates/omni-connector-py/src/policy/registry.rs) |
| Capture a batch | Model output and completion events → reserved output and owned host snapshots | [Snapshot code](crates/omni-connector-py/src/snapshot), [copy lifetime](docs/output-snapshots.md) |
| Build the next input | Ordered rows, accepted token ranges, stream history and terminal state → model payload or a buffered step | [Producer](crates/omni-connector-py/src/producer), [policies](crates/omni-connector-py/src/policy) |
| Encode and deliver | Payload → MessagePack bytes, then a keyed send outcome | [Codec](docs/payload-codec.md), [endpoint](crates/omni-connector-py/src/endpoint), [transport](docs/runtime-transport.md) |
| Consume | Receive credit and provider claim → decoded data, metadata update, ready or failure signal | [Receiver](crates/omni-connector-py/src/receiver), [worker integration](../vllm_omni/worker/rust_full.py) |
| Retire | Abort, finish or shutdown → cancelled work, drained completions or quarantined resources | [Core contract](docs/runtime-contract.md), [progress loop](crates/omni-connector-runtime/src/progress.rs) |

For a duplex example, the Nemotron producer preserves the order of
each stream while other streams can use free slots. An ordinary frame's
deadline starts when its batch is dequeued. Waiting for an earlier
frame can consume that budget. Terminal work keeps its original admission
deadline through the backlog. A pending host copy can still delay
later rows.

## Run a worker check

Use a Linux checkout with this fork's vLLM, model and test dependencies.
Install stable Rust, a C/C++ toolchain, and allow the test processes to
share a writable `/dev/shm`. See the [SHM filesystem requirements](docs/native-shm.md#build-and-verify).
Run from the repository root. Use the same Python interpreter for the
build and the workers. The [TTS study](../benchmarks/distributed/omni_connectors/tts/README.md)
uses a separate release build with all Cargo features and a build record.

```sh
export PYO3_PYTHON="$(command -v python)"
export CARGO_TARGET_DIR="$(mktemp -d)"
cargo test --locked --manifest-path rust/Cargo.toml --workspace
cargo build --locked --release --manifest-path rust/Cargo.toml -p omni-connector-py
cp "$CARGO_TARGET_DIR/release/lib_omni_shm.so" "$CARGO_TARGET_DIR/_omni_shm.so"
export PYTHONPATH="$CARGO_TARGET_DIR:$PWD${PYTHONPATH:+:$PYTHONPATH}"
python -c 'import _omni_shm as m; print(m.__file__, m.POLICY_API_VERSION)'
python -m pytest -q -o addopts= \
  tests/worker/test_rust_full.py::test_three_stage_native_path_has_no_python_transport_callbacks
```

The four CPU cases exercise streaming and full delivery over locked and
atomic SHM. The test makes the old callbacks raise. It uses synthetic
model outputs. For the registered-memory providers, repeat the build
with `--features control-zmq` and copy the resulting extension again.
This builds the vendored ZeroMQ library. Vendor packages and device
access remain separate requirements.

For a separate functional probe on two assigned CUDA devices, use
the Qwen3-Omni benchmark driver. This example creates a fresh output
directory and scope, selects atomic SHM, and runs one warm-up and
one sequential request. It requires the full model and dependencies.
The smoke test accepts a development extension without a release manifest.

```sh
out=$(mktemp -d)
python benchmarks/distributed/omni_connectors/benchmark_qwen3_omni.py \
  --campaign full --backend rust_full --mode atomic --smoke --tripwires \
  --model Qwen/Qwen3-Omni-30B-A3B-Instruct --output-dir "$out"
```

Use the [Qwen3-Omni path probes](../benchmarks/distributed/omni_connectors/qwen3_omni.md#exercise-fallback-detection-separately)
to check that every stage loaded the intended build and that the native
counters advance on both edges. A successful import, valid configuration
or playable waveform alone cannot prove that a particular backend ran.

## Additional data paths

**KV transfer.** The [native session](crates/omni-connector-py/src/kv/session)
tracks a request across extraction, rank-specific transfer, optional
prefetch, receive, assembly and release. A provider miss and a successful
destructive claim have different retry rules. A receiver that has already
claimed a bad payload must surface the failure. It cannot safely fetch
the same bytes again. The [Python adapter](../vllm_omni/distributed/omni_connectors/native_kv.py)
is the entry point for the native path. For A and D with the default SHM
provider, see [Python sender shutdown](docs/connector-handoff.md#shut-down-a-python-shm-kv-sender).

**Diffusion.** Some stages exchange tensors through a provider and a
receipt, some receive conditioning in the engine request, and some
also need a KV cache. An engine-only prompt transformation should
produce no worker SHM traffic. See [stage payloads](docs/diffusion-stage.md),
[request validation](../vllm_omni/worker/rust_request.py) and the
[controller](../vllm_omni/worker/rust_diffusion.py).

**Providers.** These are the native profiles implemented in this fork.
Each has its own startup checks. A profile that runs with an SDK test
double still needs validation on the target service and hardware.

| Provider | Native work | Requirements and limits |
| --- | --- | --- |
| SharedMemoryConnector | Keyed publish and claim, visibility, wakeups, scoped cleanup | [Linux SHM](docs/native-shm.md), locked or atomic |
| MooncakeStoreConnector | Store operations, polling and ordered delivery | [Store SDK](docs/native-endpoints.md#key-value-stores) and [ordered links](docs/ordered-store-links.md) |
| YuanrongConnector | Store operations, polling and ordered delivery | [Store SDK](docs/native-endpoints.md#key-value-stores) and [ordered links](docs/ordered-store-links.md) |
| NixlConnector | Descriptor exchange, read lifecycle and source retirement | [Registered memory](docs/registered-memory.md) |
| MooncakeTransferEngineConnector | Registered host buffers and peer-coordinated writes | [Paired TCP profile](docs/mooncake-transfer.md) |
| MoriTransferEngineConnector | Registered accelerator buffers and receiver-driven reads | [MoRI device profile](docs/device-read.md), CPU doubles only |
| YuanrongTransferEngineConnector | Registered accelerator buffers and receiver-driven reads | [Yuanrong device profile](docs/device-read.md), CPU doubles only |

MoRI and Yuanrong TransferEngine have experimental direct, single-rank
cache and ordered worker paths. Each endpoint needs a supervised rank.
Both reject diffusion payload handoffs. See the [device limits](docs/device-read.md)
for the control protocol and outstanding accelerator checks.

### Startup and recovery

- Use one deployment scope and consistent worker settings on both
  ends of each edge. Check peer identities, topology and extension
  compatibility before admitting work. An unsupported graph or provider
  must fail startup.
- On abort, stop granting work for that stream. A timeout after a
  provider starts I/O may leave its outcome unknown. Keep affected
  resources alive until completion or quarantine, even if the caller
  has already returned. Do not replay an uncertain publication.
- To roll back, stop admission, drain or isolate outstanding transfers,
  and restart all stages together with a fresh scope, explicitly selecting
  Python and removing any native endpoint overrides.

## Measurements

Start with the [experiment plan](../benchmarks/distributed/omni_connectors/results/experiment-plan.md)
for the comparisons and controls. The [two-process replay](../benchmarks/distributed/omni_connectors/shm_pipeline.md)
measures a different workload from [Qwen3-Omni inference](../benchmarks/distributed/omni_connectors/qwen3_omni.md).
The [transport adapter guide](docs/worker-adapter.md) describes arm D.
Check the source revision beside each reported result before comparing runs.

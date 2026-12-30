# Native diffusion stage payloads

`VLLM_OMNI_CONNECTOR_BACKEND=rust_full` selects the native synchronous
diffusion adapter. Build the [connector extension](native-shm.md) with
`STAGE_TRANSFER_API_VERSION = 1`. The model runner supplies its raw
requests, gathered outputs, device and process groups. Rust selects fields,
constructs and validates receipts, obtains the consensus of all ranks,
and applies the received data.

`KVTransfer.stage_transfer` borrows the session installed as the diffusion
payload manager. An external diffusion KV service may separately own model
KV. Its presence leaves the payload manager in place. Session shutdown
fences new work and cancels outstanding transfers. The endpoint retains
its provider lease until each admitted call returns. The model thread runs
one collective sequence at a time. A background KV probe uses no collective.
A stage payload cannot turn a terminal KV error into a successful forward.

## Routes

| Pipeline | Handoff | Receiver behavior |
| --- | --- | --- |
| Wan 2.2 EG | Encode to denoise and decode | Receives `prompt_embeds` and any available negative embedding, image condition and conditioning metadata |
| Wan 2.2 EGD | Encode to denoise, then denoise to decode | Uses the same conditioning contract and a second receipt for `latents`. The middle stage resolves its incoming source independently of its outgoing edge |
| MiniMax H3 disaggregated and Turbo | AR encoder to DiT | The TP leader publishes `encoder_output` under a worker admission UUID. The DiT leader claims the terminal frame and broadcasts conditioning |
| MiniMax H3 disaggregated decode, including the 16-card profile | AR encoder to DiT, then DiT to VAE | Uses the same verified encoder handoff. Decoder options and latents travel inline |

The SHM and NIXL profile variants select their respective endpoint
implementations. An unavailable provider fails at startup. The endpoint's
own binary and device requirements still apply.

### Startup and external routing

The engine checks the complete local graph and all worker reports before
accepting mixed-stage requests. Each stage has one local replica. Only an
explicitly declared H3 worker edge can select the default SHM provider.
Direct SHM and store peers compare their effective layout or store identity.
For H3 each DiT rank verifies the actual encoder deployment. The leader also
probes a NIXL source at its bound address and checks its incarnation. The
engine retains the resulting authorization and binds each handoff to its
own stream. A missing or changed binding is an error.

A public `run()` call returning input for a later stage carries the actual
data. The H3 encoder returns a terminal frame. Wan preserves the gathered
fields inline on that step and skips publication on every rank. The next
call validates the returned payload before admitting a new request and
issues a fresh, internal inline receipt. Returned handles, endpoint
addresses and receipts cannot select an existing connector object.
These rules apply to both inline and subprocess clients.

### Explicit receipts

A successful send replaces only the fields actually transferred with
`_stage_payload_transfer` in each gathered output. The descriptor contains
`key`, `from_stage`, `to_stage`, `size_bytes`, `metadata` and `payload_keys`.
The canonical key uses the external request ID when present, the source
stage and chunk zero. The resolved source uses `engine_input_source` first. The
destination is the local stage. Backend metadata is request-scoped.
For native sends, a separate v3 receipt travels from the worker
output through the engine and internal IPC to the receiving worker. It
binds the request, edge, offered fields and the exact descriptor. A short
digest in the descriptor detects a lost or changed receipt. A native NIXL
send can use its own attested host, port and generation without a prior
KV transfer. Any concrete peer already configured for that source must
agree. A wildcard or `auto` binding alone cannot authorize an address.

Each send gets a fresh 128-bit random identifier, including a provider
rejection. The receipt keeps the canonical key and identifier. Delivered
payloads retain the v2 wire key layout, with the reserved `omni-stage-v2-`
prefix followed by the SHA-256 digest of the canonical key and the identifier.
Every rank verifies both before accepting the descriptor. A late read or
cleanup can affect only that publication. An old descriptor cannot claim
the next publication for a reused request ID, even at identical size.
Legacy receivers follow the explicit wire key. Legacy non-versioned
senders and implicit routes have no per-publication replay guarantee.

The [shared protocol](../../docs/design/feature/omni_connectors/stage_payload.md)
also allows a trusted stage to override the key and either stage. The native
adapter treats those keys as opaque. It rejects path components, empty keys
and keys longer than 255 bytes. The stage's configured backend and deployment
remain fixed. If the descriptor omits metadata, sender discovery uses the
effective source in `payload_sender_info` or `kv_sender_info`. A supplied
sender endpoint must match the configured or request-scoped peer. Legacy
receipts can omit size, generation and field list. When supplied, size and
field declarations are checked against the actual claim. The provider must
honor a supplied generation.

The public engine reserves internal `_*_transfer` fields (including
`_stage_payload_transfer` and `_stage_receipt_transfer`) in client prompts in
`rust_full`. Only the inline and process stage-message constructors bind
an internal receipt to its request ID. A digest in the worker request
detects changes after that handoff. The consumer uses only the bound key.
For a legacy descriptor, a clean miss permits complete inline data if
the required set is nonempty. A successful native send requires delivery.
Malformed or consumed failures are terminal. A successful receipt removes
the handle and the internal binding on commit.

### Implicit and inline delivery

For a definite rejection, the sender preserves all inline fields, attaches
the inline disposition to the receipt and records the rejection in
`StageTransfer.stats()`. The consumer checks its `_stage_receipt_transfer`
digest and uses only inline data, even if an earlier generation still
occupies the canonical key. Both digest and receipt are cleared at commit.
The ranks compare receipt digests before consuming any input. A failed
inline decision is isolated from later sends with the same request ID.
A duplicate admitted on every rank after retirement carries its own inline
bytes and claims no shared object. The engine controls request admission
and any required duplicate suppression.
Uncertain publication fails the request and fences the exact publication
and its canonical key. A failed post-publication vote leaves
outputs unchanged. Only a still-owned SHM object can be retracted. Providers
without generation-specific reclamation retain ownership through expiry.

A complete inline handoff can proceed without probing the connector.
Without a receipt this needs at least one required field, every required
value and all optional fields. Optional-only routes still probe. With a
native receipt, absent optional fields are dropped for both delivery
outcomes. The receipt covers standard tensor, media and empty results.
A verified wire
value has highest priority, followed by `additional_information`, then
declared top-level fields. Sampling options at the top level do not prove
delivery. Both views of each duplicated payload field agree after commit.
MiniMax H3 removes stale conditioning from the original prompt before
deciding whether fresh inline conditioning is available.

The default two-second monotonic budget covers discovery and transfer
waits. A late implicit publisher can satisfy the same pending request.
The backend must distinguish a clean miss from a consumed failure. A
consumed malformed payload fails even if inline data is present.
Process-group operations also have their own collective timeout.

## Topology and tests

Use a single ordered TP × SP or HSDP shard × replicate grid covering the
diffusion world. Group dimensions, ranks and membership must agree at
startup. HSDP can overlay a single SP group covering those same ranks.
Partial overlays, mixed HSDP and TP, independent CFG, pipeline and data
replicas are unsupported for these payload routes. A KV-only stage retains
its independent KV topology.
The world leader alone opens a payload-only endpoint, claims data or
publishes it. Followers may lack gathered tensor data. Every rank must
enter active calls in the same order. A globally dummy warmup skips
transfer and fanout. A disagreement about request IDs, routes, receipt
digests or readiness fails before the corresponding mutation. An abort
that wins before a rank enters the final vote fails the whole transfer.
After casting its vote a rank installs the prepared result and honors
the shared outcome. A local failure after commit fences that session.
Remote RPCs share a send and response deadline. Without a caller deadline,
remote workers use a five-minute limit and check the death sentinel.
Full-forward
and stepwise runners release request state on both success and failure.

Run `pytest tests/diffusion/test_native_stage_payload.py tests/worker/test_rust_mixed_diffusion.py` with the compiled
extension on the Python path. It exercises both directions of Python/Rust
SHM interchange, sender rejection, stale handles, mesh agreement,
cancellation, model handoffs and concurrent KV prefetch. Building with
`--features control-zmq` also exercises the Wan NIXL profiles through
both stage clients using local sockets and a stand-in for the vendor API.

## GLM image handoffs

The verified GLM request edge accepts one active request per stage, with
prefix caching disabled. Before submitting AR work the controller snapshots
the source through the installed vLLM image parser. Accepted array and tensor
pixels must be uint8 and parse as image inputs. GLM's Hugging Face image
processor converts their channels and layout. Both stages receive the same
oriented RGB pixels. Embeddings cannot supply source pixels for editing.

A yielded GLM input carries a 65-byte `native_source_record`. Its first byte
identifies the canonicalization version. The remaining bytes identify the
source admission and bind the route, edit mode, target dimensions, target
prior, and ordered image pixels, grids and prior rows. A text request
explicitly records zero source images. Replay uses a private snapshot of
the submitted data. It may run several times and on other engines with the
same protocol. Run both ends with matching message schemas.

The record detects inconsistent edits. It grants no storage access and
provides no authentication against callers who control the complete message.
Prompt text and sampling options remain independent of the image record.
Downstream sampling overrides for the bound prior tensors are rejected.

## Request handoffs with a KV prefix

For a local two-stage AR to diffusion request the controller verifies the
resolved model graph, every source and target rank, the provider identity
and the deployment scope before accepting requests. Bagel and Bagel Think
use a shared-memory prefix for the parent and any classifier-free guidance
branches. Alpamayo2 Edge and Super receive one NIXL prefix per sample.
The Hunyuan image graph supports an explicit shared-memory or NIXL deployment.
Its stock paired RDMA profile needs a different transport contract and
fails at startup. The controller never substitutes a provider.

The scheduler sends each physical worker ID together with the UUID assigned
when that sample entered the source. Branch IDs retain their roles.
Rust derives rank keys from the graph, provider, worker and UUID.
A prompt or model-supplied `global_request_id` cannot choose a storage key.
Only a verified internal handoff carries the corresponding receipt and
NIXL contact to the receiver. Direct diffusion entry and public yield and
resume across this cache boundary are unsupported. Direct KV managers
created outside a request graph retain their existing API.

All receiver ranks must agree on the exact admission before a destructive
read. When prefetch is enabled the model thread performs this check before
launching the background read. The forward validates the same generation
before applying any data. The controller batches final release requests
by worker UUID after the parent terminates, including on abort. A branch
finishing earlier keeps its keys until the parent no longer needs them.
A stale release cannot remove a different admission of the same logical ID.
A publication still in flight at release rolls back any definite late
success. Cleanup after controller shutdown is best effort.

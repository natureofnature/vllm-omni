# Registered memory control

Build the optional native control plane with
`cargo build --locked --release -p omni-connector-py --features control-zmq -j2`
in the Rust workspace. The default build of the extension and the runtime
excludes ZeroMQ. The feature uses the Rust `zmq` crate and its pinned
`zmq-sys` dependency, which builds vendored libzmq from `zeromq-src`.
The build requires a C++ compiler. The connector core has no new dependencies.
After fetching the locked packages the build can run with `--offline`.
The [Mooncake CPU transfer experiment](mooncake-transfer.md) uses this
same optional build and a paired control protocol.
The [experimental accelerator READ profiles](device-read.md) use
authenticated one-way control for Yuanrong and MoRI.

Each producer owns a ROUTER thread. It binds before the endpoint becomes
available and never attaches to Python. A client opens one REQ socket
per operation with zero linger and one absolute deadline for send and receive.
Both ends limit frame size and queued messages per peer. The protocol
assumes trusted peers. Multiparts and additional peers can consume more
memory than a single frame. The request and response carry the same
MessagePack map fields, binary agent metadata and empty routing delimiter
as the Python NIXL connector.

A producer reserves registration capacity before publication. The host
owns the charge throughout registration and physical retirement. The
control table tracks generations and individual claims, keeps acknowledged
claim IDs until their generation retires and accepts an existing reader's
replay during shutdown. Every competing cleanup, replacement and expiry
is ordered with claim admission. A lost reply retains the claim. The last
reader's ACK retires the publication, and cleanup invalidates any matching
preparation still in progress. Deregistration is the SDK host's responsibility.
A key disappearing from the table never proves that its memory is reusable.

Published metadata must contain exactly one matching generation and no
pre-existing claim ID. A completion must identify the exact generation.
Generationless completions never unpin a buffer. A reader without an
explicit generation can first request only the key. This probe never
claims a lease. Native producers respond with the generation or a distinct
absence marker. Python responds with its usual miss marker, allowing the
reader to retry with the legacy wildcard GET. A timeout is inconclusive.

The native producer retains the last 65,536 legacy claim IDs from misses,
completions and abandoned wildcard requests. It refuses delayed wildcard
GETs with those IDs across key reuse. This bounded FIFO never evicts live
claims. Replays older than the FIFO can pin a new publication until the
process exits. Use fresh stream keys and prefer exact generations. Monitor
`legacy_evictions`, `legacy_refused`, `claimed_bytes` and `oldest_claim`
in `Usage`. A reader facing a Python producer must reconcile an unanswered
wildcard GET using the same claim ID and send the returned generation with
its completion. Legacy producers have no equivalent replay history.

Use a fresh single-use key across requests and restarts when explicitly
pairing a direct endpoint with a Python peer, including a mixed KV edge.
The Python protocol cannot prove which generation existed when a wildcard
GET was sent. That mode offers no stale-data guarantee on key reuse.
Native peers bind a discovered generation before GET. A supplied or
discovered generation never falls back to a wildcard on the same claim.
Ordered workers require native discovery. Both paths require a matching
generation and claim ID in every reply before posting a managed READ.

Run `cargo test --locked --workspace` and
`cargo test --locked --workspace --all-features`. The optional
`control` suite includes Python wire fixtures, a native loopback test
with a lost reply and a fresh socket, and concurrent claim/expiry tests.
These tests exercise control-plane contracts independently of SDK hardware.

## Native NIXL endpoints

The `control-zmq` build also exposes `NATIVE_NIXL_API_VERSION = 1`.
Install the NIXL or RIXL SDK supported by the deployed vLLM. Select
`NixlConnector` with `extra.implementation: rust` for a direct endpoint.
Ordered MRv2 transport has a separate startup check. The direct endpoint
uses vLLM's NIXL agent wrapper for SDK calls. Rust owns request state,
transfer planning, the wire codec and every registration lifetime.

```python
from _omni_shm import NativeEndpoint

with NativeEndpoint("NixlConnector", {
    "host": "127.0.0.1", "role": "sender", "zmq_port": 0
}) as tx, NativeEndpoint("NixlConnector", {"role": "receiver"}) as rx:
    peer = tx.get_connection_info()
    rx.update_sender_info(peer["host"], peer["zmq_port"])
    ok, size, receipt = tx.put("0", "1", "fresh-stream-0", {"ids": [3, 4]})
    assert ok
    assert rx.get("0", "1", "fresh-stream-0", receipt) == ({"ids": [3, 4]}, size)
assert rx.drain(timeout=5) and tx.drain(timeout=5)
```

A receiver can use forwarded metadata, per-request `source_host` and
`source_port`, or the configured sender address. An exact generation is
preferred. An explicit schema-1 descriptor without a generation bypasses
the handshake for compatibility. In that case the external owner must
keep all source memory registered until the read is physically complete.
The endpoint counts these calls as `unprotected_reads`. Configure the
sender's fixed port through the normal stage route resolver so replicas
and tensor-parallel ranks receive their own ports.

For NIXL KV caches, the owner validates the TP mapping before opening
the endpoint. Set a nonzero `zmq_port` base (default 50051). Environment
variables in the base expand before projection. The source listens on
`base + 100 + source_stage + 16 * local_rank + 1024 * replica_id`.
Request forwarding and orchestration share the rank and replica formula
with purpose offsets 0 and 200 respectively. A receiver given the source's
rank-zero contact adds only the selected source-rank offset. This applies
both to the engine's address and to `sender_host` plus `sender_zmq_port`
in a KV configuration. This explicit port is the final rank-zero listener,
including the source replica offset. A direct endpoint outside the KV
session takes its peer's exact port. A pure KV receiver opens no listener.

For payload-only diffusion the world leader alone opens the endpoint.
A fixed nonzero base uses the same stage and replica offsets as KV.
Omit the base or use zero for a dynamic port when each publication
forwards its bound address. An input-only stage never binds the source
port. An intermediate sender can also read from an upstream receipt.
When sharing a host, use distinct bases for independent deployments and
ensure their projected port ranges do not overlap.

Every tensor input is snapshotted separately. Source clones, destination
allocation and local stream synchronization happen on the invoking thread.
Finish writes on other streams before calling `put`. Receivers use their own
current accelerator unless `receive_device` is explicit. Empty tensors retain
their positions without a DMA descriptor. Non-tensor records use the native
Omni codec. Object and structured control headers always use DRAM, including
when the tensor payload is configured for VRAM. The reader owns the resulting
tensors independently.

With `rust_full`, a KV session can use the direct NIXL provider. A
host-only cache uses the existing packed KV bytes. A cache with accelerator
layers packs its header and all layers into a single uint8 tensor on that
accelerator. Layers split across different accelerators fail before
publication. The producer synchronizes packing before the runner releases
its cache blocks. The provider keeps its own registration through the
acknowledgement or unresolved transfer.

The receiver accepts either encoding. It checks the frame against the
registered length, then verifies the header, layer shapes and byte spans
before allocating output tensors. A failed decode after a claim is terminal.
The session rejects raw providers that lack independent tensor ownership.
Run `tests/distributed/omni_connectors/test_rust_kv_nixl.py` for CPU
interoperability, cancellation and malformed-frame checks.

An unanswered metadata query can produce a polling miss. Retry the same key
and peer or call `abandon_get(key)` when the request is over. A timed-out
connection that never sent the GET needs no reconciliation. When a sent
GET loses its reply the endpoint retains its claim ID, read slot and byte
reservation across per-call deadlines. A definite miss ends that ID.
Closing abandons outstanding queries. Two native control threads reconcile
abandoned or acknowledged operations independently of the SDK host. They
use bounded requests, jittered backoff and one repair at a time per peer.
Any fault after an acquired lease is terminal to the caller and raises
`PermanentTransferError`, even if physical retirement is pending.

Each endpoint has one non-daemon SDK host. Simultaneous READs use isolated
NIXL agents with distinct local names. The host opens additional wrappers
lazily and reuses only fully released slots. The publishing agent stays
independent of all READs on a duplex endpoint. The host checks cancellation
and the caller's deadline before each DMA submission and again before
handoff. It polls outstanding handles individually. It keeps both owners
after `PROC`, `ERR`, polling exceptions and logical timeouts. The source
can retire if no READ was submitted or if every submitted handle reported
`DONE`. An ambiguous local cleanup then quarantines the receiver's wrapper
and buffers for the remaining process lifetime. A handle that never reaches
`DONE` keeps its source pinned as well. Close
stops new work and waits up to 100 ms for the host. Use `drain(timeout=...)`
to retry the join. During interpreter shutdown the host retains unresolved
registrations. A vendor call that never returns can still block process
exit. Recreate endpoints in each child process after a fork.

Default limits are 1 GiB per payload, 8 GiB of owned buffers, 4,096
reservations and 16 concurrent read agents. Adjust `max_payload_bytes`,
`max_pinned_bytes`, `max_pending_transfers` and `max_read_agents` for the
deployment. Each additional agent has its own vendor runtime costs. With
multiple slots one peer may use all but one, leaving room for another peer.
Single-slot deployments use their full capacity.

The receiver reserves a slot and bytes before a remote claim. Native
discovery supports an optional size hint tied to the exact generation.
Receipts also include a size. Unknown-size peers reserve up to one maximum
payload, capped by the pool budget after subtracting unavailable bytes.
This can reduce legacy concurrency. Admission counts both directions and
serves waiting reads in arrival order among requests that fit. Exhaustion
by retained resources raises `BlockingIOError` before a claim. A payload
that exceeds the configured limit is a permanent error even when discovery
can reject it before claiming. The receiver checks the returned size before
allocation. No READ is posted for an oversized payload.

`health()` reports held bytes and entries, pending reads, deferred reads,
quarantines and the claim counters above. `read_agents` counts instantiated
wrappers and `occupied_read_slots` counts the slots in use. An unresolved
READ fault or an unanswered GET marks a live endpoint degraded.
`unanswered_gets` tracks retained queries until retry or abandonment.
Exhaustion by unavailable resources and a quarantined publishing agent
make the endpoint unhealthy. `sender_fault` reports that publishing has
stopped. Only unclaimed publications
can expire. `VLLM_OMNI_NIXL_LEASE_S` and `VLLM_OMNI_NIXL_XFER_TIMEOUT_S`
override `lease_seconds` and `transfer_timeout_s` respectively.

Run `tests/distributed/omni_connectors/test_native_nixl*.py` with the
feature-enabled extension on the Python path. The suite uses real ZeroMQ,
a CPU SDK double, both Python and Rust peers, fault injection and
subprocess teardown. Verify the actual deployed SDK and device transport
separately.


## Ordered NIXL worker links

Build the extension with `--features control-zmq` and check
`NATIVE_NIXL_ORDERED_API_VERSION == 1`. The `rust_full` deployment selects
`NixlConnector` per edge. Keep one worker replica at index zero and
TP=PP=1. Define a nonzero `zmq_port` base on each edge. For example,
the adjacent source stages 0 and 1 can share this declaration.

```yaml
name: NixlConnector
extra:
  implementation: rust
  host: auto
  zmq_port: 50091
  backends: [UCX]
```

Each source listens on the request-forwarding base plus the source stage.
In this example the two ports are 50091 and 50092. The corresponding KV
bases would project to 50191 and 50192. Startup checks for overlapping
ports across both links of an intermediate worker. The engine supplies
one deployment scope for all stages.

### Startup and peer identity

The workers can start in either order. The engine collects the actual
outbound binding from the producer and authorizes it on the receiving
worker before admitting requests. A bounded, non-claiming control probe
verifies the edge identity, protocol version and producer incarnation.
The receiver pins the contact for the lifetime of the endpoint. Repeating
the same authorization is safe. A conflicting contact or a restarted
producer requires a new binding and a fresh endpoint.

Use `host: auto` to advertise the actual worker-selected interface.
For an explicit peer pair, `sender_zmq_port` must equal the projected
forwarding port. Wildcards are invalid destinations. A successful probe
is required even for a local address. Only engine startup can invoke
the authorization methods. Metadata from a request cannot redirect a
worker link. These checks assume a trusted cluster network.

### Delivery and shutdown

The Rust producer writes one encoded frame into a registered DRAM region.
The destination copies the verified frame into independent bytes before
ACK. The worker endpoint decodes the payload once. The registration
protocol carries typed metadata separately. Device-native tensor delivery
remains available on the direct KV path.

A lane reserves the byte budget and slot before dispatch. The SDK driver
takes the runtime grant before registration and rechecks the original
deadline and cancellation state at publication. A failed frame fences
later frames of that request. Other streams can continue after a
definitive pre-publication failure. An uncertain publication quarantines
the stage. An unanswered destructive GET enters exact-generation release
without a second data claim. An outstanding READ retains the local and
remote allocations until physical completion.

The engine assigns a fresh stream UUID to each admission. Standalone
callers that reuse a physical key must release and retire the old stream
first. Retirement alone deliberately preserves a publication for its
reader. A duplicate live ordered key is an error. After explicit cleanup
seals a claimed publication, its successor waits for the exact DONE
without spending retries or extending its original deadline.

Each ordered direction has a registered dispatch host and a registered
SDK driver. A separate direct KV endpoint owns its own registration
budget and agent. Closing a worker waits within the caller's budget for
both hosts to drain. A blocked or unconfirmed SDK operation can outlive
the logical request and prevent a clean shutdown. Never reclaim those
buffers by elapsed time alone.

See `tests/distributed/omni_connectors/test_ordered_nixl.py` for the
three-stage startup checks, deterministic cancellation races, lost
responses, real control sockets and the copying SDK test double.

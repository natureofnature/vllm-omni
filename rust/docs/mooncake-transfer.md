# Native Mooncake CPU transfer experiment

This opt-in benchmark uses a supervised Linux rank on each side of a
trusted, same-host pair. It covers the direct connector and the pinned
Mooncake Transfer Engine binding. The model-facing default is unchanged.
The surface is separate from Mooncake Store. Cross-host delivery, GPU
registration and RDMA require separate qualification.

## Launch a pair

Build the [native extension](registered-memory.md) with
`--features control-zmq` and check `NATIVE_MOONCAKE_TRANSFER_API_VERSION == 1`.
Use Python 3.11 or newer. Install `mooncake-transfer-engine==0.3.14`.
Set `MC_FORCE_TCP=1` in the rank launcher before spawning either rank.
Leave `MC_USE_TENT` unset. Leave `MC_TCP_PROTO` unset or use `2`. Never
change these process settings while running. Keep other Mooncake engines
out of these ranks.

The example uses loopback and two distinct control ports. Each side must
trust the other side's configured endpoint. Reserve fresh ports on restart.
Use the same concrete local IPv4 address on both sides. A sender has
only a receiver contact. A receiver has only a sender contact. Only
`auto` can combine directions. Run the peers in separate processes.

```python
from vllm_omni.distributed.omni_connectors import ConnectorSpec, OmniConnectorFactory


def open_endpoint(sender):
    config = {
        "implementation": "rust",
        "protocol": "tcp",
        "memory_pool_device": "cpu",
        "memory_pool_size": 4 << 20,
        "host": "127.0.0.1",
        "role": "sender" if sender else "receiver",
        "zmq_port": 52001 if sender else 52002,
    }
    if sender:
        config.update(receiver_host="127.0.0.1", receiver_zmq_port=52002)
    else:
        config.update(sender_host="127.0.0.1", sender_zmq_port=52001)
    spec = ConnectorSpec("MooncakeTransferEngineConnector", config)
    return OmniConnectorFactory.create_connector(spec)
```

After both endpoints start, send `tx.put(0, 1, key, data)` and pass the
receipt as the optional fourth argument to `rx.get(0, 1, key, receipt)`.
A read without a receipt discovers the generation by key. The receipt
must match the configured peer and live publication. It cannot redirect
the connection. Allow the reader to finish before closing the producer.

## KV and diffusion stage payloads

For the narrower Hunyuan cache-only topology with two local ranks
per stage, see the [TP2 profile](mooncake-tp2.md).

For a `rust_full` pair, the KV manager can share its endpoint with the
synchronous diffusion payload worker. Both stages use the same
`omni_kv_config.connector_config` declaration, with one rank per stage
and replica zero. The example uses source stage zero and target stage one.

```yaml
type: MooncakeTransferEngineConnector
implementation: rust
protocol: tcp
role: auto
host: 127.0.0.1
zmq_port: 51901
receiver_host: 127.0.0.1
receiver_zmq_port: 52002
memory_pool_device: cpu
memory_pool_size: 4194304
```

The shared `zmq_port` is a base. Startup adds 100 and the source stage
ID exactly once for the sender, yielding 52001. The callback uses the
configured final port 52002 directly. Per-request metadata can confirm
these contacts. It cannot authorize a different peer. Both stages check
the effective endpoint before accepting a KV session. A failed vote does
not authorize deletion by logical key. The producer retains that generation
until expiry or endpoint shutdown.

KV reads deliver one verified, owned `uint8` vector to the native KV
decoder. The packed header carries the layer shapes and dtypes. Diffusion
objects retain their typed fields through the payload codec. The stage
receipt binds the handle and exact sender generation.

## Ordered worker edges

Use `rust_full` with `NATIVE_MOONCAKE_ORDERED_API_VERSION == 1`.
Set `implementation: rust` and `protocol: tcp` in each
`MooncakeTransferEngineConnector` declaration. Use the same concrete
IPv4 address for `host` and `receiver_host`, one deployment scope and a
single local replica per stage. Omit `role` on a shared declaration.
Startup adds only the source stage ID to the explicit `zmq_port`.
`receiver_zmq_port` is the exact callback port. For example, the following
contacts give a three-stage pipeline one listener per process.

| Edge | Base port | Sender listener | Receiver callback |
| --- | ---: | ---: | ---: |
| 0 to 1 | 52001 | 52001 | 52002 |
| 1 to 2 | 52001 | 52002 | 52003 |

The middle rank binds one SDK engine and registration. Its incoming
callback must equal its outgoing listener. Its two peers must be
distinct. Use matching control and transfer timeouts. Each edge has
its own `memory_pool_size` and `max_pending_transfers` quota. The
middle registration size is their sum in bytes. An 8192-byte segment
holds one frame up to 4064 bytes with the current guards. Larger
payloads require a larger pool. This rank cannot also host an independent
direct transfer engine. A neighboring SHM or store edge uses its own
transport.

Startup verifies both contacts and pins the opposite incarnation for
each direction. Restart both ends after losing a peer. Only scoped
worker keys can be claimed. An ordered source stays available until
consumption, explicit retirement or shutdown. The direct buffer TTL
does not apply. Capacity pressure defers publication under its existing
deadline without charging a send attempt. Oversize and duplicate
live frames fail.

Sender tickets record publication after the runtime grants visibility.
The SDK write requires a separate grant after a receiver supplies a
live, bounded destination. The receiver delivers only bytes checked
against the exact completion, guards and digest. Each edge report in
`Endpoint.providers()` exposes the rank-wide `transfer` counters.
Count a middle rank once. On a quarantined close, follow the supervisor
procedure below.

Orderly stop refuses new requests with an identity-bound stop reply. A
peer can still poll or fence a write already in flight. The sender keeps
the listener available for outstanding results during its bounded drain
and reports their count as `awaiting_status`. A terminal result stops
delaying shutdown one second after completion even when a cancelled
receiver never polls. This does not expire active operations or delete
replay proofs. The missing upstream
request can fail without disabling the middle worker's healthy outbound
edge. For a shared engine, `max_admissible_bytes` reports the smaller
of the two directional capacities after accounting for quarantine.

## Build identity and scope

The release binding exposes no negotiated TCP version. The launcher
and binary checks select a candidate for protocol 2. They do not attest
the negotiated path. Keep this profile experimental until the exact
binaries pass independent transport qualification, including a forced
version 1 negative control. A successful same-host round trip alone
cannot demonstrate DMA quiescence or cross-host visibility.

Startup checks the initial and current environment. It requires a fresh
rank because the SDK cannot distinguish a preloaded binding from an
existing engine. The host checks the mapped device, inode and SHA-256
of `mooncake/engine.so` and six packaged dependencies. The selected
extension SHA-256 is
`8921c3cf08dec4585405a476edfd81c2a677005889395c2e3090fc6860a7a044`.
The other pins are in `provider/device/push/profile.rs`. For each loaded
executable, a separate read-only private mapping of the same open file
must match the device and inode of every loader mapping at that path.
This compares kernel mapping identities even on overlayfs. The hash uses
the same file descriptor with stable metadata across the checks.
Keep the installation read-only for the run. These checks cannot prove
what a mutable file contained when it was first mapped. An unrelated
wheel or a different build of the same version fails explicitly.

## Transfer and memory ownership

Each endpoint registers one aligned CPU pool. The default size is 1 GiB.
The configured size must be a multiple of 4096 bytes, at least 8192.
The allocator reserves an aligned prefix page and rounds the payload
plus the 32-byte suffix guard up to a page. Guards protect both sides of
the payload. Only the payload length reaches the SDK. At most
`max_pending_transfers` leases are active per pool, default 1024.

The producer copies raw bytes and tensors before publishing a unique
generation. Structured objects use the [Rust codec](payload-codec.md).
Choose an application key that identifies one publication. The wire key
is `key@from_to`. A duplicate live publication is refused. Use
`cleanup(key, from_stage, to_stage)` for a logical key or
`cleanup(wire_key)` for a wire key. Neither cleanup nor expiry can
release data under an active write. Default `buffer_ttl_seconds` is 300.

A Python Mooncake peer can query published metadata. Native discovery
also reads legacy replies and refuses them before sending a transfer.
Legacy pulls have neither generation checks nor reliable cancellation.
The native request uses a distinct prefix and carries no address. The
producer asks only its configured peer for a single live destination
matching the operation, both endpoint incarnations, exact length and
source generation. The callback hands back a validated region under a
lease. Both sides require an isolated, trusted control network. These
checks provide no authentication against hostile peers.

A sender grants the SDK call once. Loss of a reply leads to status
queries under the original deadline. A fence can prevent dispatch until
the grant. A 4096-entry completion journal allows replay. Retiring a
journal entry leaves that source generation retired. An unknown outcome
cannot authorize release of an exposed destination.

The host hashes the canonical request and exact source bytes on a
successful return. The receiver copies the data, checks both guards
and verifies the bound digest before handing out the owned copy. The
same checks apply to late successful completions. A matching digest
alone never overrides an error. Raw `get` results have `tensor`,
`as_tensor(dtype, shape)`, `to_bytes()` and `release()`. They can outlive
the registered pool. Structured results are decoded once.

## Shutdown and failure handling

Use a process supervisor with a watchdog independent of the Python GIL.
One non-daemon interpreter thread hosts Rust SDK work. The default transfer
deadline is 30 seconds and individual control calls use up to 250 ms.
Set `transfer_timeout_ms` and `control_timeout_ms` for the workload.
KV cancellation revokes the grant for an unsent pull. Discovery is a
synchronous, non-destructive control call. An abort cannot interrupt a
socket poll already in progress, so return can wait for the smaller of
the remaining control timeout and the transfer deadline. A late discovery
reply cannot authorize a new pull for that cancelled transaction.
A timeout after posting is a terminal read error. The endpoint reconciles
an exposed destination in the background. After 64 unsuccessful
unanswered reconciliation attempts it retains the unresolved region
permanently. An operation-matched pending reply resets this count.
A failed SDK write pins both
sides. Quarantined bytes and slots continue to count against capacity.
`health()` reports writes, completion polls, verified guards, outstanding
and quarantined bytes, and the largest payload that can still fit after
temporary leases retire. It reports cumulative successful SDK write
time in `sdk_write_ns` and the extra copies, guards and digest work in
`source_verify_ns` and `receive_verify_ns`. Report these separately from
end-to-end timing. Verification remains enabled in every run.

Call `close()` and then `drain(timeout=...)`. Close stops admission
and waits up to 100 ms for the owner. If drain stays false after the
supervisor's deadline, fail the rank and terminate the process without
Python finalization. Never reuse its registrations. A blocked SDK call
can outlive the close caller and may block interpreter shutdown. If the
binding holds the GIL, the external supervisor must enforce the deadline.
A new rank must use a fresh endpoint pair. A surviving peer retains its
own uncertain registrations.

Run `cargo test --locked --features control-zmq -p omni-connector-runtime --test transfer`
in the Rust workspace. With the extension on the Python path, run
`pytest tests/distributed/omni_connectors/{test_native_mooncake_transfer,test_ordered_mooncake}.py`.
The Python tests substitute the SDK and use real native control sockets.

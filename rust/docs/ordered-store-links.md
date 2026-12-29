# Ordered worker store links

The native extension advertises `RUNTIME_PROVIDER_API_VERSION == 1`.
`Endpoint` accepts an optional `extra["runtime_links"]` mapping.
For example, one stage can receive from Mooncake Store and send to
Yuanrong through a single runtime.

```python
extra = {
    "wakeup_scope": deployment_uuid,
    "runtime_links": {
        "inbound": {
            "source": 0,
            "target": 1,
            "name": "MooncakeStoreConnector",
            "extra": mooncake_options,
        },
        "outbound": {
            "source": 1,
            "target": 2,
            "name": "YuanrongConnector",
            "extra": yuanrong_options,
        },
    },
}
talker = native.Endpoint(1, "ar", True, extra, max_active)
```

Supply only the directions used by the stage. The constructor validates
each adjacent edge, role, scope and [vendor configuration](native-endpoints.md).
`SharedMemoryConnector` may occupy either direction. Two SHM directions
share one backend. Omit `runtime_links` for the original SHM constructor.
No vendor clients or SDK threads are created for SHM.

## Deployment

Select `VLLM_OMNI_CONNECTOR_BACKEND=rust_full` and use ordinary
`input_connectors` or `output_connectors` declarations. The loader adds
one deployment scope and projects both incident edges into each transport
worker. `runtime_links` is internal. Pure SHM keeps its original constructor,
and engine-only stages create no worker endpoint.

One side may specify the whole edge. If both declare it, each role is
validated first. The loader compares native defaults, rejects duplicate
claims by the same role and refuses to collapse conflicting settings.
One shared spec cannot express different host-local settings or credentials
on its two sides. The loader rejects such differences, including credentials
in metadata URLs, without logging the values.

One-sided worker limits and model policy options are preserved in the
shared spec. Conflicting explicit values are rejected in either declaration
order. The ordered Yuanrong adapter treats a zero client timeout as the
SDK default on both modern and legacy installations.

The current engine-only Higgs v2 graph has no adjacent transport edges.
Hybrid graphs with an engine-only edge beside a worker store edge are
unsupported. The worker rejects extra projected directions instead of
opening a synthetic SHM endpoint.

At startup, `describe_runtime_links` parses the same Rust settings as
the live endpoint, without opening a client. Worker reports carry the
provider name, physical edge, scope-bound shared configuration digest,
local configuration digest and credential presence. Neither digest
includes URL user information, queries, fragments or credential fields.
Each report must match the engine's expectation for that worker, and
the shared digest must agree across each pair. Matching identities do
not test service connectivity. The `joined` counter confirms a store
host was reaped, distinct from `stopped`, which marks the end of its
Rust loop. Worker close remains retryable until all pumps and SDK
threads have been joined.

## Wire and ownership

The [ordered runtime](runtime-transport.md) supplies encoded frames and
logical keys. Each SDK sees just a byte string and a bounded ASCII key.
The key starts with `omni_`, followed by hex SHA-256 over the little-endian
u64 scope byte length, scope bytes and logical key bytes. Its suffix is
`@source_target` for Mooncake or `:source_target` for Yuanrong. Both sides
use the same deployment-unique scope and unique per-admission stream IDs.
Do not recycle stream IDs or scopes. Store reads are non-destructive,
and eviction belongs to the service. This namespace is specific to ordered
links. It requires no out-of-band receipt.

Each SDK direction has one registered non-daemon Python thread running
a Rust loop. That thread creates, invokes and drops one client. Runtime
workers use a bounded Rust ticket queue per direction and never attach
to Python. A write waiting for dispatch reserves its FIFO head and lane
slot. The host must acquire a one-shot runtime permit before entering
the SDK. A deadline or cancellation winning that grant race prevents
publication. The expired operation is request-local. A deadline after
the grant is ambiguous and quarantines the stage. Writes retain the
source until the synchronous SDK returns.
The runtime owns retries. One read ticket issues one probe, including a
zero key wait on legacy Yuanrong. A missing key may be retried only after
the old probe has returned. A blocked call occupies its lane. The other
direction can progress if the SDK releases the GIL.

`Endpoint.providers()` reports each edge, including SDK calls, successful
returns, misses, queue depth, in-flight tickets and shutdown state.
Physical returns can include late operations. Use `Endpoint.counters()`
for accepted deliveries and applied input counts. An ambiguous write
cannot be retried or promoted to success by late completion.

## Shutdown

The private runtime exists before any host can start. A weak shutdown
handle lets a failing host fence all admissions and wake the receive
pump without joining its own worker. Startup waits up to 30 seconds
across hosts. A failed or interrupted launch seals all lanes, stops the
runtime and spends up to one second draining started hosts. An unresolved
host retains its resources. The startup exception records this as a
note or, on Python 3.10, a `rollback_warning` attribute.

Call `Endpoint.close(timeout)` explicitly. It rejects a call from the
endpoint's own SDK host, seals queued work and uses a shared time budget
for runtime shutdown and thread joins. A fault or incomplete drain reports
`quarantined`. A later close can join after the SDK returns. A Mooncake
teardown exception remains visible on later closes without calling the
SDK a second time. A return of
`quarantined` never authorizes reusing outstanding resources.

As a fallback on orderly interpreter exit, idle SDK hosts wake within
100 ms to check the Python main thread and signal a terminal error to
the pump if it has exited. SHM-only endpoints have no such hosts. An
SDK that never returns can block interpreter exit indefinitely. If every
host is busy, the main thread's death can go undetected until one
returns. An SDK that holds the GIL can also delay Python calls and
timeout reporting. A wedged process needs an external supervisor.
Use a dedicated registered thread for `run()`. A thread pool can start
joining its tasks before CPython marks the main thread as stopped.
Always close the endpoint before shutting down such a pool.

## Verification

Build with `cargo build --locked --release -p omni-connector-py` from the
Rust workspace and expose the resulting extension as `_omni_shm` on
`PYTHONPATH`. Run `cargo test --locked --test transport` and the Python
suites in `tests/distributed/omni_connectors/test_ordered_stores.py` and
`rust/crates/omni-connector-py/tests/test_ordered_shutdown.py`. The latter
also runs standalone under each supported Python interpreter with just
the matching extension. It supervises a deliberately stalled child.

# Native connector endpoints

An ordinary connector edge opts in with `extra.implementation: rust`.
Omitting the setting keeps the Python implementation by default. The
`rust_full` worker choice requires native endpoints on its edges and stamps
that choice into the serialized stage configuration. An explicit conflicting
choice, an unsupported provider, an incompatible extension or a platform
override without native support fails initialization. Endpoint selection and
deployment scope do not change the model's compile cache key.

The factory resolves the native choice before consulting the Python
constructor registry. `_omni_shm.NativeEndpoint` implements the
`OmniConnectorBase` contract and exposes `NATIVE_ENDPOINT_API_VERSION = 1`
through the extension. Rust KV and diffusion code can call the same endpoint
through `provider::NativeEndpoint`. MRv2 continues to use one ordered endpoint
per stage. Both owners use the same SHM implementation.

Ordinary endpoints are available to the factory and KV manager. The Python,
`python_batch` and `rust_helper` MRv2 send workers need publication callbacks
or a batch lease. Their startup rejects a native payload endpoint. Choose
the ordered Rust worker for native MRv2 delivery.

## KV receive cancellation

The native KV session reserves the request and all known sample and
companion IDs through the final collective. Aborting an active member
revokes the transaction across polling attempts. The provider must
obtain a grant before unlinking a shared segment, sending a destructive
GET or PULL, posting a device read, or invoking a store get. Cancellation
before a grant leaves the publication available to a successor.

Scheduling a different prefetch can displace an unused lease or an
attempt that the provider confirms missed. The original request can
then fetch synchronously. In-flight probes stay available for adoption.
An orphaned claim that finishes before adoption stays fenced until
explicit abort to avoid treating consumed data as a miss.
An explicit abort of a sample or companion fences the parent while
there is an outstanding probe. A confirmed miss lifts that fence when
no other claim succeeded or remains uncertain. A partially consumed
parent stays fenced until an explicit abort of that parent.

An unsent first GET or PULL cannot consume the publication. A paired
Mooncake receiver retires its unexposed destination before reporting
this outcome. NIXL retries of an unanswered GET keep one pending grant
and the same claim ID, even if a later connection cannot send. Only
the matching negative reply settles this as a miss. The same rule
applies to local SHM misses before unlink and registered READ requests
that were never sent or were explicitly declined. A failed SDK call
or lost reply alone does not establish that the key was untouched.

After a grant the provider retains its operation until actual completion
or quarantine. A cancelled caller cannot install the returned cache.
Store probes never delete by name. An SDK call that outlives the caller
continues to occupy that key and slot until it returns. Use unique keys
on [mixed NIXL edges](registered-memory.md) and on opaque store services
that cannot identify a generation.

## Linux shared memory

[Build the extension](native-shm.md#build-and-verify) and put it on the
Python path for both processes. The following round trip uses a fresh scope.

```python
from uuid import uuid4

from vllm_omni.distributed.omni_connectors import ConnectorSpec, OmniConnectorFactory

options = {"implementation": "rust", "wakeup_scope": uuid4().hex}
spec = ConnectorSpec("SharedMemoryConnector", options)
with OmniConnectorFactory.create_connector(spec) as endpoint:
    sent, size, handle = endpoint.put("0", "1", "example", {"tokens": [7]})
    assert sent
    assert endpoint.get("0", "1", "example", handle) == ({"tokens": [7]}, size)
```

Use the same scope and publication mode on both ends. The deployment loader
generates a scope when none is supplied. Explicit stage IDs enable peer
visibility checks and stage FIFO wakeups. For compatibility with direct
legacy users, a connector can also open without a scope or stage identity.

| Scope | Publication | Physical key |
| --- | --- | --- |
| Deployment | Locked | Scope prefix and key digest under a POSIX key lock |
| Deployment | Atomic | Key digest in the private deployment directory |
| Legacy | Locked | Validated single POSIX component under a key lock |
| Legacy | Atomic | Key digest in the parent-process directory |

Legacy peers must share a parent process and choose the same publication
mode. Their empty visibility files carry no mode or liveness proof. The
ordered runtime and stateless batch APIs continue to require scoped names.
Atomic publication uses `extra.atomic_chunk_shm: true` and requires Linux
tmpfs support for anonymous files and links through `/proc/self/fd`.

The endpoint uses the [native payload codec](payload-codec.md), including
for byte strings. A handle must refer to the requested key in the current
deployment. A missing or busy item or an expired receive before claim returns
`None`. A destructive claim consumes the key once. Oversized, truncated or
undecodable data then raises `PermanentTransferError`. Cleanup checks the
published inode to protect newer generations. A busy claim makes `cleanup`
return `False` and preserves the record for a later retry. Ordinary prefix
cleanup skips busy keys and counts the other removals. An ambiguous
link error fences the key for this endpoint's lifetime, including after a
peer claims the data. The endpoint tracks the possible inode for cleanup.

Closing prevents new leases, interrupts blocked wakeup waits and fences
publication. A send already past the final admission check completes link
and bookkeeping before close returns. Calls still encoding cannot link
after close. Other admitted operations retain the provider until they
return. Wakeup probes and cleanup after shutdown are harmless.

## Key-value stores

`MooncakeStoreConnector` and `YuanrongConnector` use the same native factory
and payload codec. Install the corresponding vendor SDK on each process
that opens a client. Rust imports the SDK at client creation. The Python
connector registry and serializer are outside this path.

For the experimental TP1 handoff see [request KV caches](#experimental-store-request-kv-caches).
Ordinary endpoint operations use the following conventions.

| Provider | SDK module | Wire key | Read behavior |
| --- | --- | --- | --- |
| Mooncake Store | `mooncake.store` or older `mooncake` | `key@from_to` | At most 20 attempts, 50 ms apart |
| Yuanrong KV | `yr.datasystem.kv_client` or older `datasystem.kv_client` | `key:from_to` | Probe until the key-wait budget expires |

Mooncake takes `host`, `metadata_server`, `master`, `segment`, `localbuf`,
`proto` and `rdma`. Setup enables soft pinning for writes. Yuanrong takes
`host`, `port` and `get_sub_timeout_ms`. Both SDK generations use
`WriteMode.NONE_L2_CACHE_EVICT`. A broken SDK or incompatible call
signature raises an error.

Yuanrong 0.10.1 reads with `get([key], False)`. Its missing-key status
starts with `code: [Key not found],`. Rust retries misses every 10 ms
within `get_sub_timeout_ms` (default 1000). Zero allows one probe.
An in-flight probe can outlive this budget. Other RPC errors propagate.
The separate optional `request_timeout_ms` sets the SDK's client-wide
`req_timeout_ms` for reads and writes. Omission or zero uses the SDK
connection timeout (9000 ms by default on 0.10.1). The legacy package
takes the key wait as its third read argument and rejects the separate
client-wide setting.

Successful writes return the encoded length and no handle. Reads are
non-destructive. Choose deployment-unique logical keys when sharing a
service. As in the Python implementations, cleanup leaves eviction to the
store. A malformed frame raises `PermanentTransferError`.

Ordinary operations call the SDK synchronously. The deadline API isolates
up to 32 simultaneous calls per endpoint with no waiting queue. The
deadline covers retries and the wait for the synchronous SDK. As with
other Python threads, timely wakeup requires the SDK to release the GIL
while blocking. An expired deadline or unavailable capacity returns
`None`. An abandoned call retains its read slot until the SDK returns.
Only another read of that same key is blocked. A concurrent write can
satisfy a waiting read. Late results are discarded. `health()` includes
outstanding reads and writes, abandoned reads and SDK error details.

Each deadline call runs Rust code on a one-shot, non-daemon Python
thread. `close()` prevents new operations, wakes deadline waiters and
allows 100 ms for retirement and joins. An idle client's SDK teardown
runs on its own tracked, non-daemon thread within that wait budget. A
failed retirement thread start raises and keeps the client fenced until
a later `close()` or `drain()` retries the start. Dropping that endpoint
without a retry releases the client. An admitted write can still finish.
The last lease schedules SDK release. Check `health()["drained"]`
after close or wait with `drain(timeout=seconds)`. A false result means
the process still owns outstanding work or resources. Python waits for
non-daemon threads during shutdown, so a permanently stalled SDK can
delay process exit despite the bounded drain. During interpreter shutdown,
once Python's main thread has stopped, an `atexit` close runs SDK teardown
inline because starting a new thread is unsafe at that point.

### Experimental Store request KV caches

Under `rust_full`, the `alpamayo2_edge`, `alpamayo2_super`, `bagel` and
`bagel_think` request graphs support a dedicated local Store with one
sender and one receiver. Both stages use TP1, one replica, synchronous
handoff and a shared Linux boot and monotonic time namespace. Keep
`enable_kv_async_prefetch` disabled. Start an isolated, disposable Store
service on this host. Reference the same named connector from stage 0
(`output_connectors.to_stage_1`) and stage 1 (`input_connectors.from_stage_0`).

```yaml
connectors:
  cache:
    name: MooncakeStoreConnector
    extra:
      implementation: rust
      host: 127.0.0.1
      master: "127.0.0.1:50051"
      metadata_server: "http://127.0.0.1:8080/metadata"
      proto: tcp
      experimental_store_cache: {max_keys: 128, max_bytes: 268435456, ttl_ms: 30000}
```

For `YuanrongConnector`, replace the three Mooncake settings after `host`
with `port: 35001`. Adjust the ports for the local service. Both profiles
require the literal loopback address. Keep all service and worker traffic
on a trusted host. The checksums detect corruption and key substitution.
They provide no authentication.

Choose positive integer limits. Each launch admits up to `max_keys` (at
most 65,536) physical streams and charges up to `max_bytes` (at most
1 TiB) for framed payloads, including uncertain writes. Each sample or
classifier-free guidance branch costs a separate key. Release, abort
and expiry never refund these budgets. Exhaustion requires a fresh
launch. Allow additional space for service metadata and local buffers.

Each cache sender admits one SDK write at a time. If a cancelled PUT
is still running, the next send fails immediately with
`Store cache write slot unavailable`. Its key and attempted bytes remain
charged. Wait until `health()["outstanding_writes"]` reaches zero before
admitting fresh work on a healthy endpoint. A PUT timeout stops the
endpoint. The session's `store_fences` counts all reserved, active,
retryable, published, consumed, failed and aborted keys.

The controller verifies the live endpoint profiles before exchanging
per-launch identifiers. Rust binds both identifiers and the deployment
scope to the physical key. Each frame carries its key digest, length,
integrity digest and expiry. The earlier of publication and handoff
deadlines limits the entire group. A confirmed miss can be retried with
the original ticket. Corruption, a partial claim or an uncertain SDK
outcome terminates the group. The receiver installs a complete group once.

`ttl_ms` (at most 600,000) limits logical access. Store eviction can lose
unread data earlier, including when a contributing sender exits. No path
deletes keys or guarantees service retention through sender exit. Keep
both ranks alive through delivery, close and drain each endpoint, then
tear down the isolated service to reclaim retained objects. A stalled
SDK call holds its client and buffers until return. Treat a failed drain
as an outstanding operation and supervise the ranks accordingly.

## Verification

Run these checks from the repository root after building the extension.

```sh
python -c 'import _omni_shm as m; assert m.NATIVE_ENDPOINT_API_VERSION == 1'
python -m pytest -q tests/distributed/omni_connectors/test_native_endpoint.py
python -m pytest -q tests/distributed/omni_connectors/test_native_stores.py
python -m pytest -q tests/worker/test_rust_store_cache.py
```

The tests exercise both directions with a Python peer, the four layouts,
deadline and handle faults, cleanup after key reuse, and a separate writer
process that exits immediately after publication.
The store tests use SDK doubles to verify both module generations, reference
wire interoperability, retry timing, bounded concurrency and shutdown.
Run separate service checks with the production SDK and server version
before making deployment or performance claims.

# SharedMemoryConnector

## When to Use

Best for single-node deployments where stages run on the same host. It is
auto-configured when no explicit connector is specified for an edge.

## How It Works

All payloads are serialized and stored in shared memory; the SHM segment name
is returned in metadata. The default Linux implementation uses `/dev/shm`.

## Configuration

```yaml
connectors:
  connector_of_shared_memory:
    name: SharedMemoryConnector
```

The optional `extra.atomic_chunk_shm` setting uses a private, deployment-scoped
directory under `/dev/shm` on Linux. Both ends must use the same option and
scope. The sender writes an anonymous tmpfs file with `O_TMPFILE`, then
uses `/proc/self/fd` to link it at the hashed chunk key. If the sender
dies before publication, the kernel reclaims the file when the last
descriptor closes. After publication the key is the only name. The
reader that unlinks the key consumes the open
file. Use this mode only for unique, single-consumer chunk keys. Cleanup
remains keyed by the original request and chunk IDs. Cancellation and reads
compete to unlink the same key. The link commits the send. A later wakeup
or descriptor-close failure cannot turn that send into a retry.

Both modes return `None` for a missing key, a busy lock or a transient open
failure. Once a reader has unlinked a payload, an I/O or decode failure raises
`PermanentTransferError`. The caller must report that failure once and stop
polling the consumed key.

Each scoped connector holds a shared directory lock for its lifetime.
Atomic mode locks the chunk directory. Locked mode uses a dedicated
`_posix_v1` guard directory for the scoped segments and per-key locks.
Closing the last peer or starting a different deployment can retire that
directory only after acquiring an exclusive lock. This also reclaims
published but unread chunks left by a killed sender. The cleanup scans
only this user's locked scopes and leaves live peers and older unguarded
directories alone. Startup also attempts to retire the requested scope before joining. The exclusive lock prevents a restart from removing another live peer’s payloads.

## Notes

- Auto-mode uses SharedMemoryConnector if no connector is declared for an edge.
- An explicit SHM connector `stage_id` takes precedence. The transfer manager uses `omni_kv_config.stage_id` when present and falls back to the outer model or diffusion config's `stage_id` before computing the receive route.
- For synchronous diffusion payloads, only the rank selected by `is_data_transfer_rank()` initializes the configured SHM connector at runner startup. This publishes the receiving stage ID before the first `put()`. Other ranks keep lazy access to the connector.
- If connector creation or publication of the stage marker fails, the synchronous diffusion runner stops at startup with a stage-specific error. Check the preceding connector logs and the permissions on `/dev/shm`. Normal shutdown removes the receiver's marker.

---

## Design

### 1. Overview

`SharedMemoryConnector` is the default same-node connector in `vllm_omni/distributed/omni_connectors`. It is designed for stage-to-stage transfer when producer and consumer processes run on the same host and can access the same shared-memory segments.

The connector provides a unified `put()` / `get()` API for arbitrary Python objects while keeping the control plane lightweight:

- The payload is serialized by the connector.
- The serialized bytes are placed in shared memory.
- The queue/control plane only carries a small metadata handle.

This makes `SharedMemoryConnector` the simplest connector in the OmniConnector family and the default fallback when an edge does not explicitly configure another backend.

### 2. Relationship with the OmniConnector System

`SharedMemoryConnector` implements `OmniConnectorBase`, so it follows the same lifecycle and API contract as the other connectors:

- `put(from_stage, to_stage, put_key, data)`
- `get(from_stage, to_stage, get_key, metadata=None)`
- `cleanup(request_id)`
- `health()`
- `close()`

Within the larger system:

- `load_omni_transfer_config()` automatically fills missing edges with `SharedMemoryConnector`.
- Callers interact with the connector exclusively through the `put()` / `get()` / `cleanup()` contract — the connector does not require caller-specific logic.

Compared with the remote Mooncake-based connectors, `SharedMemoryConnector` is intentionally minimal and local-only.

### 3. Design Goals

The connector is built around the following goals:

- **Low-friction local transfer** for single-node multi-process pipelines.
- **Unified object semantics** for arbitrary Python payloads.
- **Small control-plane overhead** by passing only metadata through queues.
- **Zero external dependencies** beyond Python shared memory and the existing stage utilities.

It is not intended to provide cross-node transfer, RDMA, or raw tensor zero-copy semantics across processes.

### 4. Core Design

#### 4.1 Serialization Model

`SharedMemoryConnector` always starts from a Python object and serializes it through the shared Omni serializer:

```python
payload = self.serialize_obj(data)
```

This keeps the connector behavior consistent with the rest of the connector stack:

- producer code does not need connector-specific serialization logic
- consumer code always receives the original object after deserialization
- the connector can reuse the same serializer used by other backends

#### 4.2 Shared Memory as the Data Plane

The Linux connector opens the shared-memory file directly under `/dev/shm`.
This avoids an independent Python resource tracker unlinking a later payload
when the original process exits.

With an explicit `wakeup_scope`, use the same scope and mode at both ends.
Staged peers publish `locked-v2` or `atomic-v1` in their visibility markers.
A sender checks for a matching, locked marker before writing. Each connector
holds its marker lock until close. Startup and peer discovery can remove
unlocked markers and their matching FIFOs left after a crash. Visibility
does not confirm delivery. Upgrade peers together.

The locked segment name is `omni_shm_v1_{uid}_{scope_hash}_{key_hash}`.
The hashes are lowercase SHA-256 hex of the UTF-8 scope string and logical
key. Use the first 24 characters of the scope hash and the entire key hash.
Without a scope, the locked connector keeps the legacy single-component key
as its segment name. Use a distinct explicit scope for each deployment.

The connector stores a small metadata object such as:

```python
{
    "shm": {"name": ..., "size": ...},
    "size": ...
}
```

This metadata is passed over the control plane and allows the downstream stage to locate the shared-memory segment.

#### 4.3 Locking Model

To avoid races between the producer and consumer, the connector uses a lock file per request. The default Linux path is:

```text
/dev/shm/shm_{segment_name}_lockfile.lock
```

Locking is done with `fcntl.flock`:

- producer uses `LOCK_EX`
- consumer uses `LOCK_EX | LOCK_NB`

Both sides acquire an exclusive lock. This ensures that the shared-memory segment is not read while it is still being written and makes the handoff safer in a multi-process environment.

### 5. Put / Get Flow

#### 5.1 Producer Flow: `put()`

The producer-side flow is:

1. Serialize the input object to bytes.
2. Compute the payload size.
3. In locked mode, acquire the exclusive lock for this key.
4. Write an anonymous tmpfs file and link it under the final name. Both
   modes require Linux `O_TMPFILE` and `/proc/self/fd`. A killed writer
   cannot leave a partial payload under the final name.
5. Return lightweight metadata to the caller.

The returned tuple is:

```python
(success, serialized_size, metadata)
```

where `metadata` contains the shared-memory handle needed by the consumer.

#### 5.2 Consumer Flow: `get(metadata=...)`

The primary consumer path is metadata-driven:

1. Verify that the handle name matches the key and deployment.
2. In locked mode, acquire the exclusive lock without waiting.
3. Open and unlink the segment to claim it, then read the open file.
4. In locked mode, remove the lock file before releasing the lock.
5. Deserialize the bytes and return the object.

This is the path used by the current stage-to-stage connector flow.

#### 5.3 Key-Based Reads: `get(metadata=None)`

Streaming receivers derive the segment name from the key and deployment.
They follow the same claim and decode steps as a handle-based read.

### 6. Key Implementation Characteristics

#### 6.1 All Payloads Use Shared Memory

`put()` writes every serialized payload to shared memory. The connector has no
inline-payload path or size threshold.

#### 6.2 Per-Key Cleanup

The receiver unlinks the segment on claim. If the receiver never reads it,
`cleanup(key)` attempts to unlink the exact key passed to `put()`. The sender
checks the tracked inode before removing a pending payload. Exact cleanup
skips untracked keys. Callers must use a fresh transport key for each
admission so a later prefix cleanup cannot affect a new request.

#### 6.3 Normal Shutdown

`close()` cleans up pending keys, removes this connector's visibility marker,
and releases its wakeup resources. A sender can still see the stage while
another connector for that stage has a marker in the same scope.

### 7. Data Flow in the Pipeline

The typical flow with `SharedMemoryConnector` is:

```mermaid
sequenceDiagram
    participant SenderStage
    participant SharedMemoryConnector
    participant QueueOrControlPlane
    participant ReceiverStage

    SenderStage->>SharedMemoryConnector: put(from_stage, to_stage, put_key, data)
    SharedMemoryConnector->>SharedMemoryConnector: serialize object
    SharedMemoryConnector->>SharedMemoryConnector: write bytes to shared memory
    SharedMemoryConnector-->>SenderStage: metadata {shm, size}
    SenderStage->>QueueOrControlPlane: forward connector metadata
    QueueOrControlPlane->>ReceiverStage: task + connector metadata
    ReceiverStage->>SharedMemoryConnector: get(from_stage, to_stage, get_key, metadata)
    SharedMemoryConnector->>SharedMemoryConnector: read bytes from shared memory
    SharedMemoryConnector->>SharedMemoryConnector: deserialize object
    SharedMemoryConnector-->>ReceiverStage: (data, size)
```

This is a classic split-control-plane / data-plane design, but constrained to a single host.

### 8. Strengths and Trade-offs

#### Strengths

- Very simple deployment model.
- No external service dependency.
- Fits naturally into the existing queue-driven orchestration flow.
- Good default for local multi-process pipelines.

#### Trade-offs

- Same-node only.
- Full object serialization and deserialization are still required.
- Resource cleanup depends on the normal consumer path.
- Shared memory capacity is limited by host configuration.

### 9. Summary

`SharedMemoryConnector` is the baseline local transport for the OmniConnector system. Its design is intentionally straightforward:

- serialize object
- place bytes in shared memory
- pass metadata through the control plane
- deserialize on the receiving side

It plays two important roles in vLLM-Omni:

1. It is the simplest production-ready connector for same-node stage pipelines.
2. It serves as the automatic fallback connector when no explicit edge transport is configured.

Although the current implementation is deliberately minimal, it provides the foundation for reliable local connector semantics and keeps the stage communication model uniform across the system.

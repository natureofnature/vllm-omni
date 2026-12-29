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

## Verification

Run these checks from the repository root after building the extension.

```sh
python -c 'import _omni_shm as m; assert m.NATIVE_ENDPOINT_API_VERSION == 1'
python -m pytest -q tests/distributed/omni_connectors/test_native_endpoint.py
```

The tests exercise both directions with a Python peer, the four layouts,
deadline and handle faults, cleanup after key reuse, and a separate writer
process that exits immediately after publication.

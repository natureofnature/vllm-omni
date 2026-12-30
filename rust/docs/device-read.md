# Experimental one-way accelerator reads

**Contract-tested with CPU doubles. Hardware unverified.** This profile
covers direct, cache-only and ordered worker `YuanrongTransferEngineConnector` and
`MoriTransferEngineConnector` pairs. It requires a supervised rank on
each end, a preconfigured trusted network and a pinned accelerator
stack. The regular Python backend is unchanged. Diffusion payload
handoffs refuse these profiles.

Build the [registered-memory extension](registered-memory.md) with
`--features control-zmq` and verify `NATIVE_DEVICE_READ_API_VERSION == 1`.
The optional RustCrypto `hmac` and `sha2` dependencies authenticate
control messages. A build without this feature cannot open these
endpoints.

## Configure one edge

Choose a fresh scope and an independent, random 32-byte key per edge
and launch. Inject its 64 hex characters into each rank's environment
through the deployment's secret mechanism. Pass only the variable
name, beginning with `VLLM_OMNI_READ_KEY_`, to the connector. Never
share a secret between separate edges. Authenticate and isolate the
network separately. The message authentication code provides no
confidentiality or protection against misuse of observed SDK access
keys. Do not use this protocol with untrusted peers.

The two ranks share the same stage IDs, scope, credential and SDK
profile. Use an explicit numeric local accelerator index and an IPv4
address on each host. The sender owns the control port. The receiver
can start first and verifies the sender on its first discovery.
Unknown options are rejected before starting an SDK. Both SDKs use
their own dynamically bound port and must report a nonzero value.

```python
from vllm_omni.distributed.omni_connectors import ConnectorSpec, OmniConnectorFactory

base = {
    "implementation": "rust",
    "experimental_read": True,
    "wakeup_scope": deployment_scope,
    "control_key_env": "VLLM_OMNI_READ_KEY_FIRST",
    "from_stage": 0,
    "to_stage": 1,
    "memory_pool_size": 64 << 20,
    "max_pending_transfers": 8,
    "control_timeout_ms": 250,
    "transfer_timeout_ms": 30000,
    "shutdown_grace_ms": 5000,
}

if sender:
    base.update(role="sender", host=sender_ip, zmq_port=52001)
else:
    base.update(
        role="receiver", host=receiver_ip,
        sender_host=sender_ip, sender_zmq_port=52001,
    )

base.update(protocol="ascend", memory_pool_device="npu:0")
endpoint = OmniConnectorFactory.create_connector(
    ConnectorSpec("YuanrongTransferEngineConnector", base)
)
```

The Yuanrong profile uses `openyuanrong-datasystem==0.10.1`. It checks
the loader file and the mapped CPython 3.12 x86-64 Linux binding with
SHA-256 `408357101bc4ec818e2e8497f178cdd1d04fc553309bc5328bda9e43d245f6f2`.
It requires Torch NPU, the CANN/HIXL dependencies and a working
`ascend` device. Only an NPU pool can be registered. The worker invokes
`batch_transfer_sync_read`. The binding has no per-call timeout argument.

For MoRI, replace the final two statements with the following launcher
inputs. Obtain digests from an independently qualified deployment
manifest. Match the exact version of the installed `amd_mori` distribution.

```python
base.update(
    protocol="rdma",
    memory_pool_device="cuda:0",
    sdk_version=qualified_version,
    sdk_sha256=pybinds_digest,
    sdk_application_sha256=application_digest,
    sdk_io_sha256=io_digest,
)
endpoint = OmniConnectorFactory.create_connector(
    ConnectorSpec("MoriTransferEngineConnector", base)
)
```

This path requires ROCm Torch, the Python sources from
`ROCm/mori` commit `06bfcfcb2788a23c62bbeea17844628b3a3fbf73`,
simulation disabled and all three mapped libraries from the same
installed package. Their names are `libmori_pybinds.so`,
`libmori_application.so` and `libmori_io.so`. Only the RDMA backend
with one queue pair and one worker is requested. Leave
`MORI_DISABLE_AUTO_XGMI` unset or set it to `1` before importing MoRI.
The pinned SDK can select XGMI automatically if this value starts
with `0`, so the profile refuses that setting. The pinned
[MoRI engine sources](https://github.com/ROCm/mori/blob/06bfcfcb2788a23c62bbeea17844628b3a3fbf73/src/io/engine.cpp#L144-L147)
read the setting when [creating the backend](https://github.com/ROCm/mori/blob/06bfcfcb2788a23c62bbeea17844628b3a3fbf73/src/io/engine.cpp#L280-L343)
and [checking P2P support](https://github.com/ROCm/mori/blob/06bfcfcb2788a23c62bbeea17844628b3a3fbf73/src/io/engine.cpp#L477-L482).
The RDMA branch checks the dynamically bound port at lines 321–335.

## Cache-only activation

For an isolated cache transfer, use `VLLM_OMNI_CONNECTOR_BACKEND=rust_full`
and the same provider, credentials, scope, device and registration
settings on each stage as above. Start with the shared `base` options
before applying direct sender or receiver fields. Set the vendor
protocol, device and all required ABI pins. Configure the two hosts
on the shared edge. This example uses Yuanrong.

```python
edge = {
    **base,
    "type": "YuanrongTransferEngineConnector",
    "role": "auto",
    "protocol": "ascend",
    "memory_pool_device": "npu:0",
    "host": sender_ip,
    "receiver_host": receiver_ip,
    "zmq_port": 52001,
}
omni_kv_config = {
    "stage_id": stage,
    "omni_from_stage": "0",
    "omni_to_stage": "1",
    "rank_mapping": {"from_tp": 1, "to_tp": 1},
    "need_send_cache": stage == 0,
    "need_recv_cache": stage == 1,
    "connector_config": edge,
}
```

The session supports one pipeline rank, one tensor rank, one local
replica and exactly one cache direction. The stage-0 sender binds the
base port plus the existing cache offset of 100. The receiver verifies
the fixed contact through authenticated discovery. A request that
supplies a conflicting contact fails. An accelerator pool disables
asynchronous KV prefetch. All expected cache samples and shards must
validate before activation. Owned copies survive registration teardown.
Do not combine this endpoint with stage payload keys.

One revocable receive lease covers the cache request, its samples and
companions, and all polling attempts. Aborting any active member revokes
the lease. A queued caller wakes immediately and relinquishes its slot
even if a preceding SDK call is blocked. The owner takes a grant before
the generation-specific CLAIM and another before SDK submission. If
revoked between these steps, it returns that exact claim without starting
the transfer. After submission, cancellation suppresses delivery while
the owner retains both registrations through completion or quarantine.
An individual poll timing out does not revoke sibling attempts.

Run `pytest tests/distributed/omni_connectors/test_read_kv.py` for the
CPU doubles. No shipped model configuration enables the profile.

## Ordered worker links

Use `VLLM_OMNI_CONNECTOR_BACKEND=rust_full` with one worker rank and
replica zero per stage. Verify `NATIVE_DEVICE_READ_ORDERED_API_VERSION == 1`.
For each edge, both stages reference the same named connector. For
example, this Yuanrong declaration uses an explicit device index in
each rank's visible devices.

```python
connectors = {
    "first": {
        "name": "YuanrongTransferEngineConnector",
        "extra": {
            "implementation": "rust",
            "experimental_read": True,
            "role": "auto",
            "host": sender_ip,
            "receiver_host": receiver_ip,
            "zmq_port": 52001,
            "control_key_env": "VLLM_OMNI_READ_KEY_FIRST",
            "protocol": "ascend",
            "memory_pool_device": "npu:0",
            "memory_pool_size": 64 << 20,
            "max_pending_transfers": 8,
        },
    }
}
```

The sender binds the base port plus the source stage ID. Set distinct
fixed contacts and a different credential for each leg. A middle rank
checks that its two decoded keys differ before any device registration.
The launcher must enforce this across nonadjacent legs as well. Each
worker needs only the keys for its incident links. Ordered MoRI RDMA
uses the exact pins described above. For the separate, Linux-only
three-stage XGMI experiment, see [supervised XGMI](xgmi-supervision.md).

Each direction has its own SDK owner, engine and registered pool.
Startup opens the local links before peer authorization. The controller
checks both edge reports and the bound sender. A separate authenticated
challenge pins both endpoint incarnations to the deployment, stages and
SDK settings. Preparation proves peer identity and liveness only. If a
second engine fails to open, the worker retires the first.

Publication uses the normal ordered ticket and sequence number. It
becomes visible when the sender commits a staged frame. The receiver
reserves its destination and release capacity before CLAIM. It checks
the live receive permit again at SDK submission. Cancellation between
the checks releases the exact claim without posting a read. Ambiguous
completion holds the buffers and fails the lane. Verified bytes leave
registered storage before the worker decodes them. RELEASE progresses
independently of outbound capacity and scheduler readiness. Exhausting
the release retry window fails the ordered lane.

An unclaimed attempt that reaches its own transfer timeout leaves the
receive credit live until its original deadline or cancellation. One
read-only discovery may finish after the local attempt, with its slot
held until it returns. Its control timeout is capped by the credit
deadline. Only a full discovery timeout or a definite peer error
establishes loss of the source. There is no receiver heartbeat at the
sender. If a receiver dies holding a claim, the supervisor must retire
the group. A timeout alone never releases that registration.

Ordered publications have no TTL. They retire on withdrawal, shutdown
or the matching RELEASE. A live claim outlasts withdrawal. Do not set
`buffer_ttl_seconds` on an ordered route. The CPU checks in
`tests/distributed/omni_connectors/test_ordered_read.py` cover full and
streaming policies, stalls, cancellation, restart, failed opens and
lost release. Two real engines on one device and the effect of a
blocking SDK call on other Python threads remain unverified. Use a
supervisor with a deadline outside the process.

## Read and release

Publish with `endpoint.put(0, 1, key, value)`. The return tuple contains a
success flag, byte length and receipt. Read with
`endpoint.get(0, 1, key, metadata=receipt)`, or omit the receipt for
authenticated discovery of a fresh, single-use key. The optional
`get_with_deadline` argument is an absolute monotonic time in seconds.
An unclaimed miss may be retried. A post-claim error is terminal.

Structured data uses the native payload codec. Raw tensors and bytes
produce an owned device buffer with `as_tensor(dtype, shape)`,
`to_bytes()` and `release()`. Keep views only as long as needed. They
do not alias registered storage.

A MAC binds version, direction, endpoint, scope, stages and SDK profile.
Each response also covers a digest of the exact nonce-bearing request.
Only the authenticated claim unlocks the bounded source descriptor. An
accepted claim pins its generation until the holder releases it. The
default 300-second `buffer_ttl_seconds` applies only to unclaimed
direct and cache publications. A receiver checks lengths, offsets, guards, digest and
the completion of its single SDK operation. A late result cannot be
published to a cancelled caller. A queued read that expires before
dispatch gives up its queue slot. Only a verified release or confirmed
absence of a claim permits the sender to reuse a published region.

After local quiescence, the SDK owner retries the exact release on a
lost acknowledgement. It never replays the device operation. Each
attempt takes at most 100 ms of control time. A separate queue holds up
to `max_pending_transfers` releases, with a minimum capacity of two and
a maximum of 256. A full queue delays further claims. If another SDK
call occupies the owner through a release's deadline, it makes one
final attempt of at most 100 ms when it can service that release again.
This attempt cannot extend the retry window. Unconfirmed releases
count as release errors and prevent a clean drain. An attempt started
just before expiry has only the remaining window. At shutdown, at most
256 overdue entries can add 25.6 seconds of final control waits to the
owner's work. A caller's bounded `drain` may therefore return false
before the owner finishes.

The MoRI receiver issues `batch_read` and waits for one successful
status. The existing Python MoRI sender issues `batch_write`. Record
the transfer direction, staging copies, digest checks, accelerator,
driver, firmware and binary identities for every measurement.
These paths cannot establish a language-only performance comparison.
No Mooncake CPU result qualifies either hardware profile.

## Shutdown and validation

An SDK error does not establish quiescence. A stalled call retains the
engine, both registrations, descriptors and pending status. A deadline
prevents late delivery. A foreign call holding the GIL can delay the
actual Python return beyond that deadline. Only a confirmed successful return permits
reuse. An ambiguous outcome or failed unregister can pin memory for
the lifetime of the rank. Keep a watchdog outside the interpreter.
The pinned [MoRI binding](https://github.com/ROCm/mori/blob/06bfcfcb2788a23c62bbeea17844628b3a3fbf73/src/pybind/pybind_io.cpp#L182)
releases the GIL in `TransferStatus.Wait`.
Blocking calls on both stacks still need device validation.

Stop admitting work, then call `close()` and `drain(timeout=...)`.
An idle sender stops admitting claims immediately and keeps its control
listener available for outstanding releases through `shutdown_grace_ms`
(default 5000 ms, range 1 to 30000 ms). The receiver uses that same
setting for each release retry window, starting at local quiescence.
Choose a grace period that covers the slowest expected outstanding
read. A longer drain wait cannot extend the listener's grace period.
A false result after the supervisor's deadline requires retiring the
rank. A blocked non-daemon SDK worker can otherwise prevent process
exit. Never reuse the old edge identity or registration on restart.
Inspect `health()` for outstanding reads and claims, held bytes,
verified reads, `pending_releases`, release errors and drain state. The health check reports
local state only.

Run `cargo test --offline --locked -p omni-connector-runtime --features control-zmq --lib control::read`
in the Rust workspace and
`pytest tests/distributed/omni_connectors/test_native_{device_read,read_shutdown}.py`
with the extension on the Python path. These tests use CPU doubles for the
accelerators and vendor bindings. Hardware qualification still requires
both real peers, a negative control, release and registration reuse,
timeout, cancellation and peer death on each pinned stack.

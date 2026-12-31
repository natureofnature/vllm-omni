# Worker payload and KV handoff

Linux shared memory (SHM) is the primary path. On both workers, use matching
`SharedMemoryConnector` options in `extra`. Set `atomic_chunk_shm` to true for
atomic or false for locked. Use a new `wakeup_scope` on each deployment or
restart. The [loader](../../vllm_omni/distributed/omni_connectors/utils/initialization.py)
supplies one when omitted. Share it across peers launched separately.

Set `VLLM_OMNI_CONNECTOR_BACKEND` before launch.

* A (`python` or unset) is the Python reference.
* D (`rust`) selects Rust transport for ordinary model runner v2 payloads only.
  It selects neither a native KV session nor a native KV endpoint.
* E (`rust_full`) selects native payload processing, transport and
  [KV sessions](../../vllm_omni/distributed/omni_connectors/native_kv.py).

[E startup](../../vllm_omni/worker/rust_full.py) rejects missing extension APIs
and unsupported routes. To fall back, restart all workers with `python` and
remove `extra.implementation=rust`. That [factory option](../../vllm_omni/distributed/omni_connectors/utils/config.py)
selects only a provider. It does not enable native payload processing.

## Follow an ordinary output in E

1. The [runner](../../vllm_omni/worker/omni_model_runner.py) calls `reserve_output`
   before asynchronous materialization. A token identifies the batch through
   publication, failure or cancellation.
2. After the copy event, [Rust](../crates/omni-connector-py/src/snapshot/tx.rs)
   routes accepted rows, sets full-payload token ranges and masks failed rows.
   Python keeps sampled IDs, request errors and client output. The [producer](../crates/omni-connector-py/src/producer)
   runs the stage policy in order and buffers rows or publishes a packet.
3. Declaring an edge does not start a read. For SHM, `register_receivers`
   binds a request to a stream. For an eligible request, [`credit`](../crates/omni-connector-py/src/receiver/mod.rs)
   supplies the next key and optional deadline. The [endpoint](../crates/omni-connector-py/src/endpoint/receive.rs)
   asks the runtime to read only that key. Unregistered streams get no read.
4. At `_sync_native_data_plane_payloads`, Python resolves scheduled slots.
   [Native install](../crates/omni-connector-py/src/endpoint/install.rs) merges
   fields and reconciles decode spans. It checks ownership before committing
   each row. Failure stops the step without rolling back prior rows. Contiguous
   CPU storage may be shared. Device-resident fields are detached and cloned.

**Deferred outputs in A and D.** The runner stores the [`reserve_outputs`](../../vllm_omni/worker/omni_data_plane.py)
map in `output._native_output_admissions`. Direct callers deferring work across
scheduler updates must pass the unchanged map as `admissions` to `enqueue_outputs`
or `complete_outputs`. [Untagged calls](../../tests/worker/test_late_output_admission.py) bind at entry.

**Use distinct internal request IDs.** On MRv2 worker payload edges,
`_prepare_native_data_plane` uses `OmniRunnerDataPlane` in A and D and
`RustFullDataPlane` in E. On native request edges in E, `_omni_data_plane`
is `None` and the hook returns immediately. On worker payload edges it registers
new requests before handling terminal and abort IDs. Finishing an old request and
adding a new one under the same internal ID in one scheduler step can silently
discard the new payload even with a different stream UUID. There is no guard.

## Follow a KV transfer in E

The [autoregressive runner](../../vllm_omni/worker/omni_ar_model_runner.py)
gives `send_outcomes` block IDs, sequence lengths and borrowed caches. The
[KV session](../crates/omni-connector-py/src/kv/session/send.rs) extracts layers
in block order and publishes by rank pair. The [diffusion runner](../../vllm_omni/diffusion/worker/diffusion_model_runner.py)
calls `receive_multi_kv_cache_distributed` or consumes a prefetched result.
Check per-request failures and the KV attached to the request and sampling parameters.

## Know when storage is free

**SHM chunks and KV.** One reader claims each packet by unlinking its name
before reading, under a key lock (locked) or inode lock (atomic). Missing
or busy keys can be polled again. Decode failure after claim is terminal.

Linux can reclaim the unlinked storage once all descriptors and mappings
are gone. [Rust `claim_named`](../crates/omni-connector-shm/src/transfer.rs)
reads into an owned byte vector and drops the file on return. [Python `_claim_bytes`](../../vllm_omni/distributed/omni_connectors/connectors/shm_connector.py)
closes its descriptor in `finally`. Neither keeps an SHM mapping. CPU KV
tensors can reference local decoded bytes in A. [E copies into CPU tensors](../crates/omni-connector-py/src/kv/wire.rs).

**Separate cases.** On CUDA, `with_stream_fence` waits for the final device
read of a borrowed packet, including on failure. For generation-bound [NIXL](../crates/omni-connector-runtime/src/control/lease.rs),
the last active claim's acknowledgement retires the generation. Later readers
can miss. Duplicate acknowledgements cannot release another claim. Capacity
stays charged through deregistration. [SDK doubles](../../tests/distributed/omni_connectors/test_native_nixl.py)
check this contract only. Timeout alone cannot establish copy completion.

## Shut down a Python SHM KV sender

In A and D, the [autoregressive runner](../../vllm_omni/worker/omni_ar_model_runner.py#L232-L242)
detaches its Python KV sender at shutdown when all three conditions hold.

* The [manager](../../vllm_omni/distributed/omni_connectors/kv_transfer_manager.py#L1429-L1442)
  is exactly `OmniKVTransferManager` with `need_send_cache` enabled and
  `need_recv_cache` disabled.
* The manager already owns an open instance of exactly
  [`SharedMemoryConnector`](../../vllm_omni/distributed/omni_connectors/factory.py#L95-L106).
  An explicit `extra.implementation=rust` selects a native endpoint and skips this path.
* The [connector](../../vllm_omni/distributed/omni_connectors/connectors/shm_connector.py#L820-L845)
  has a nonempty `_wire_mode` and holds the shared scope lock.

The sender waits for any in-flight publication, blocks further writes and
stops prefetch. The manager stays installed with lazy initialization disabled.
The sender skips per-key cleanup, closes its wakeups, drops its visibility
marker and releases the scope lock. If a cleanup step raises, `finally` blocks
still attempt the remaining steps and call `super().shutdown()`.

To retain unread KV, a peer must continuously hold the shared lock for the
same `wakeup_scope` and layout (locked or atomic). Once the last holder
leaves, [scope retirement](../../vllm_omni/distributed/omni_connectors/connectors/shm_connector.py#L254-L274)
can remove unread keys. This can happen at detach if no peer holds the lock.
Later joiners have no retention guarantee, even during base runner shutdown.

## Retire SHM KV safely in E

For a bound sender, wait until **all intended reads in the group have completed
or been abandoned**. Manual `manager.release_cache_streams([parent_stream])`
can unlink unclaimed packets. Pass the parent stream UUID as 32 lowercase
hex digits without hyphens. Release skips hyphenated UUIDs. A [classifier-free guidance companion](../crates/omni-connector-py/src/kv/session/outbox.rs)
release alone leaves the group live.

[Retirement](../crates/omni-connector-shm/src/cache.rs) uses a fixed 4 ms retry
budget per call for busy requested keys. Later publications or releases, including
`release_cache_streams([])`, attempt a bounded subset of pending work. Each
unrequested key gets at most one attempt per pass. There is no idle reaper
and these retries cannot recover a release RPC that never reached the worker.

The count measures direct removals. Zero can reflect prior consumption, lock
contention or an error during unrelated cleanup. A positive count can still
leave work pending. A direct I/O error can raise after partial cleanup.
In [`manager.stats()`](../crates/omni-connector-py/src/kv/session/mod.rs),
`cache_retiring` tracks pending work. A busy lock can leave `cache_last_error`
empty. A previous error can persist after recovery.

Save `connector = manager.connector` before closing a KV writer.
[`close()`](../crates/omni-connector-py/src/provider/mod.rs) fences new work and
shares a fixed 100 ms wait budget across outstanding leases and cleanup.
Neither budget caps total call duration. A normal return can leave cleanup
pending. [Check](../../tests/worker/test_rust_kv_retirement.py) `connector.drain(timeout=0.5)`
and retry or report incomplete shutdown if it returns false.

## Local checks

From the repository root with the [worker prerequisites](../README.md#run-a-worker-check), run

```sh
export PYO3_PYTHON="$(command -v python)"
export CARGO_TARGET_DIR="$(mktemp -d)"
cargo build --locked --release --manifest-path rust/Cargo.toml -p omni-connector-py
cp "$CARGO_TARGET_DIR/release/lib_omni_shm.so" "$CARGO_TARGET_DIR/_omni_shm.so"
export PYTHONPATH="$CARGO_TARGET_DIR:$PWD${PYTHONPATH:+:$PYTHONPATH}"
python -P -m pytest -q -rs -o addopts= \
  tests/worker/test_shm_worker_chain.py tests/worker/test_late_output_admission.py \
  tests/worker/test_kv_sender_shutdown.py tests/worker/test_rust_kv_retirement.py \
  tests/distributed/omni_connectors/test_native_kv_transfer.py::test_shm_kv_head_order_survives_source_reuse
```

The [Python sender tests](../../tests/worker/test_kv_sender_shutdown.py) cover
both layouts, the last holder leaving and failures during cleanup. The
subprocess cases use Python and Rust receivers, mock
`OmniGPUModelRunner.shutdown` and let the sender exit normally. They do
not exercise signal handling.

The [chain test](../../tests/worker/test_shm_worker_chain.py) checks `tx_output_counts()`
and `install_counts()`. The separate [device test](../../tests/distributed/omni_connectors/test_rust_kv_device.py)
needs two CUDA streams. It skips on a non-CUDA platform or without CUDA.
A skipped case is unverified.

## Source map

The proposed Rust `omni_connectors` directory and single `connector.rs` facade
are not implemented. The [workspace](../Cargo.toml) has four crates.

| Crate | Responsibility |
| --- | --- |
| [`omni-connector-core`](../crates/omni-connector-core/src/lib.rs) | Send state, cancellation and deadlines without PyO3 |
| [`omni-connector-runtime`](../crates/omni-connector-runtime/src/transport.rs) | `Transport`, progress and operation ownership |
| [`omni-connector-shm`](../crates/omni-connector-shm/src/lib.rs) | `ShmBackend`, [scope](../crates/omni-connector-shm/src/scope.rs), publication, claim and KV retirement |
| [`omni-connector-py`](../crates/omni-connector-py/src/lib.rs) | PyO3 bindings, payload policies, codec, KV sessions and providers |

Rust calls Torch through Python. Model callbacks, stream and event setup,
execution and scheduling stay with the existing workers.

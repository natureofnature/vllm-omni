# Native model-output snapshots

The AR runner selects the extension only for an attached data plane with
`backend == "rust_full"`. The extension advertises `SNAPSHOT_API_VERSION = 1`.
The Python and transport-only controls keep their existing materializers.

## Ownership

A Rust `SnapshotPlan` uses the torch pytree ABI to identify leaves and
reconstruct their containers. It groups dense, unquantized tensors by dtype
and device, calculates checked offsets and packs one live prefix per group.
Unexpected sparse and quantized layouts fail explicitly on this path.
An existing slab can be borrowed only when a producer opts in and the
contiguous views share storage in exactly the requested order.

The runner still chooses the producer and copy streams, waits for the previous
slot's copy event, and records the new event after enqueueing the transfers.
A pending slot cannot be reused. Torch owns device allocations, launches the
copies and records stream lifetimes. The plan retains the slabs and rebuilds
the host views over independent storage. Shorter steps copy the live prefix.
Deferred full-payload outputs retain their own copies on the original device,
including CPU staging tensors that may be overwritten by the producer.

## Materialization

After the copy event, Rust slices only accepted token rows, preserves local
axes inside request lists, and resolves sparse audio by declared request ID.
An invalid sparse declaration suppresses the step. Misaligned lists lose the
affected field. Only the declared request-invariant embedding keys broadcast.
Owned disjoint views can be handed off directly. Overlapping storage and
repeated empty tensors are isolated before publication.

The Rust partitioner creates the flattened connector and client channels.
The runner retains the existing pooling alias contract, model-owned callbacks
and terminal handling. Qwen3-Omni's compact Talker hook uses Rust to capture
the last scheduled row of each request before the next batch and applies its
frame validity mask after host transfer. Final generation audio remains a
client-only output.

## Verify

[Build the extension](native-shm.md#build-and-verify), then run from the
repository root with the extension on PYTHONPATH.

```sh
python -c 'import _omni_shm as m; assert m.SNAPSHOT_API_VERSION == 1'
python -m pytest -q -m cpu \
  tests/worker/test_rust_output_snapshot.py \
  tests/worker/test_omni_ar_model_runner.py \
  tests/worker/test_async_copy_tensor.py \
  tests/model_executor/models/qwen3_omni/test_qwen3_omni_forward_contract.py
```

The integration tests run the real AR sampling and materialization methods
with small CPU payloads, synthetic sampling and event doubles. Deployment
validation must separately exercise asynchronous copies on a device.

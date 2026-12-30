# Linux shared-memory backend

`omni-connector-shm` implements scoped SHM I/O. `omni-connector-py` exposes
it as `_omni_shm`. In the stateless `rust_helper` path, Python owns
serialization, scheduling and retry decisions. The synchronous helper has
no worker threads, queue or implicit replay. See the [worker guide](../README.md)
for the stateful `rust` and `rust_full` paths.

## Build and verify

Run from `rust/` in a Python environment with this checkout's dependencies,
pytest and the scoped Python connector. Use a recent stable Rust toolchain
with Cargo, Clippy and rustfmt. Linux must provide writable `/dev/shm`,
`O_TMPFILE`, hard links via `/proc/self/fd` and POSIX shared memory.

```sh
export PYO3_PYTHON="$(command -v python)"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$PWD/target}"
cargo fetch --locked
cargo test --locked --offline --workspace
cargo build --locked --offline --release -p omni-connector-py
cp "$CARGO_TARGET_DIR/release/lib_omni_shm.so" "$CARGO_TARGET_DIR/_omni_shm.so"
export PYTHONPATH="$CARGO_TARGET_DIR:$PWD/..${PYTHONPATH:+:$PYTHONPATH}"
python -m pytest -q --confcutdir="$PWD" crates/omni-connector-py/tests
```

The tests exercise the current OmniSerde codec with real CPU tensors,
both directions between Python and Rust, atomic and locked modes, and
per-item completion ordering.

## Stateless batches

The existing Python connector owns the deployment, scope locks, markers,
pending keys and FIFO wakeups. It prepares immutable bytes and exact
physical names, checks peer compatibility and validates supplied metadata
against the expected key before calling either helper.

- `publish_batch([(name, payload, deadline), ...], callback, start=None)`
- `claim_batch([(name, expected_size, deadline), ...], callback)`

Pass a list of at most 64 items. Payloads are Python `bytes`. An omitted
size is represented by `None`. Deadlines are absolute `time.monotonic()`
seconds or `None`. The helper checks for expiry before publishing or
claiming. The caller arbitrates any timeout while I/O remains unresolved.

Optional `start(index)` must authorize each send immediately before I/O.
False skips that send and its callback. Rust releases the GIL during each operation, then invokes
`callback(index, status, data, detail)` before starting the next one.
An exception propagates immediately. The owner must retain committed
results and perform outstanding wakeups even if the callback raises.
Never resubmit a batch after partial completion.

| Status | Meaning |
| --- | --- |
| `published` | Committed. Record the decimal inode in `detail`. Build the Python handle from the name and payload length. |
| `claimed` | Destructive read succeeded. Only this result carries bytes in `data`. |
| `miss` | No payload or a busy reader lock. |
| `expired` | Deadline reached before publication or destructive claim. |
| `retryable` | Transient failure before publication or claim. |
| `permanent` | Rejected before publication or claim. |
| `unknown` | Publication cannot be ruled out. Quarantine and prevent replay. |
| `consumed_error` | Claim succeeded but reading failed. Report once and never retry. |

## Standalone endpoint

`ShmBackend(scope, stage, atomic, wakeups=True)` owns its physical resources.
Use it for native peer tests without creating a second Python connector
for the same endpoint. Its `publish(to_stage, key, payload, deadline=None)`
and `claim(key, size=None, deadline=None)` return `(status, data, detail)`.
Use `name(key)` to construct or verify handles. Close each endpoint after
the last authorized operation.

Both peers require the same explicit scope and wire mode. A visibility
marker identifies namespace and mode only. Each receiver has a private FIFO.
Snapshot `get_wakeup_generation()` before polling and use
`wait_for_change(generation, timeout)` when idle. Missing or dropped hints
require timed polling. Closing interrupts pending waits.

Both modes write data into an anonymous tmpfs file before linking it at
the final name. Atomic publication uses a scoped directory. Locked
publication uses the POSIX segment name and a per-key lock. Its scoped
wire tag is `locked-v2`. A reader unlinks before returning bytes.
Successful publication survives wakeup or cleanup failure.

`cleanup(key)` and `cleanup_prefix(prefix)` target tracked publications by
inode. Prefix cleanup matches only decimal chunk suffixes. `reap_consumed`
bounds the number of keys examined in a pass. The caller must still fence
concurrent key reuse until consumption or authorized cleanup completes.

Each endpoint holds a shared deployment directory lock throughout its
lifetime. Close attempts nonblocking inode-checked cleanup of its own
tracked keys. An exclusive last close can retire remaining segments
and lock files. After SIGKILL, a subsequent startup under the same UID
can retire abandoned scopes. The sweep checks the exact digest format,
private directory ownership and exclusive lock.

The endpoint locks its marker before linking it and creates the optional
FIFO afterwards. A peer check or fresh deployment startup can remove an
unlocked marker and its matching FIFO. Close removes empty directories.
A concurrent join retries if a last close removes the marker directory
during registration. Use a fresh scope after a crash.

# Send arbitration and the connector runtime

The standalone `omni-connector-core` crate decides the fate of **one admitted
send**. Its tests inject time and publication evidence. They run without
Python, GPUs, worker threads or shared memory. The crate has no transport
backend or binding and leaves the Python connector unchanged.

The [native SHM backend](native-shm.md) and its Python helper live in
separate crates. Run these checks from `rust/` after fetching the locked
dependencies with Cargo.

```sh
cargo test --locked --offline --workspace
cargo fmt --all -- --check
cargo clippy --locked --offline --all-targets -- -D warnings
```

## Implemented send contract

A single owner serializes admission, I/O start, result recording, cancellation
and timeout through exclusive access to a `SendOperation`. Supply absolute
`Duration` values from one monotonic origin, such as Linux `CLOCK_MONOTONIC`.
Sample nondecreasing time **inside** that serialization point. The deadline
stays fixed across attempts. The caller must drive `observe` even while I/O
blocks. The crate does not read a clock or schedule a timer.

1. `admit` creates the decision record. Use a unique generation and sequence
   pair within the owner. Never recycle the pair while callbacks can arrive.
2. `start` grants one attempt only from `Ready` before the deadline. Pass
   its token back to `complete`. A second start while busy returns `None`.
3. `complete` accepts evidence only for the active operation, generation and
   attempt. A stale callback can still trigger a due deadline through its
   observation time. Its evidence has no effect.
4. `observe`, `cancel` and `complete` return the current decision. All states
   except `Ready` and `InFlight` are final. Repeated observations return the
   same outcome.

Every call checks expiry first. At the deadline or later, `Ready` becomes
`Expired` and `InFlight` becomes `Quarantined(DeadlineInFlight)`. The table
covers events before the deadline.

| Event | Decision |
| --- | --- |
| Publication recorded | `Published`, even if cleanup or notification fails |
| Definitely unpublished transient error after withdrawal | `Cancelled` |
| Other definitely unpublished transient error | `Ready` if the attempt budget permits, otherwise `AttemptsExhausted` |
| Definitely unpublished permanent error | `PermanentFailure` |
| Publication uncertain | `Quarantined(UnknownPublication)` |
| Cancellation while ready | `Cancelled` |
| Cancellation during I/O | Stay `InFlight` until a result or the original deadline |

For a 5 s deadline, a commit recorded at 4.9 s remains successful when a
waiter wakes at 5.1 s. If I/O was unresolved at 5 s, both a waiter at 5 s
and a result first recorded at 5.1 s lead to quarantine, in either order.
A backend timestamp cannot backdate the owner's decision. A later success
cannot authorize replay.

Cancellation sets `is_withdrawn()` even if the operation already settled.
The adapter suppresses further delivery to that caller. It must still
process the outcome internally. During I/O, keep the attempt and resources
fenced. An on-time commit stands, a permanent failure remains visible to
the owner, and a known unpublished attempt cannot restart. Only uncertain
publication or unresolved I/O at expiry requires quarantine. Repeated
cancellation cannot move the deadline or release resources.

## Native runtime and Python adapter

The `omni-connector-runtime` crate uses these decisions in a threaded Linux
endpoint exposed as `_omni_shm.Runtime`. See the
[build and interoperability commands](native-shm.md) for the extension.
Each endpoint runs a sender, receiver and deadline thread. Those threads
only execute Rust. Python uses the endpoint from its model-output worker
and a blocking event bridge. PyO3 releases the GIL during waits.

- **Admission and order.** Python prepares owned bytes and supplies the key,
  stream, generation, operation ID and deadline. Reserve bounded work and
  completion capacity before handing authority to Rust. On `Full`, Python
  retains unaccepted work in order with its original deadline. Signal the
  output worker when space opens, even without another model step. Resolve
  ambiguous admission by ID before any resubmission. Dispatch only the FIFO
  head per request stream, keeping retries ahead of later sends. Expire
  queued entries independently of a blocked head.
- **Failure and notification.** Stop pending and later sends for an expired
  or cancelled request while preserving unrelated traffic. Report a terminal
  outcome once to interested callers and wake waiters even on error or
  timeout alone. Keep the decision until acknowledged by the owner.
  A quarantine decision requires the instance owner to fence the stage,
  block replay and key reuse, and track resources until it has
  independent evidence of safe release. Python queries the owner before
  declaring timeout.
- **Scope and cleanup.** One owner per connector instance coordinates both
  directions, pending keys, shared scope locks, visibility markers, wakeups
  and final close. For atomic chunks the successful link commits publication.
  A peer may claim the key before the sender processes completion. Release
  a published key only after proven consumption or authorized cleanup.
  Fence request ID reuse until old prefix cleanup finishes or restrict
  cleanup to its generation. Require exclusive ownership for deployment
  retirement.
- **Receive.** Python authorizes only the next eligible key. Retry misses
  and transient failures only before destructive claim and within the
  original deadline. After claim, deliver owned bytes or report one terminal
  error. Never poll that key again. Check generation on both success and
  failure and again after unlocked decode. Python retains model readiness
  and scheduling decisions.

### Endpoint calls

Construct `Runtime(scope, stage, atomic, send_slots, recv_slots, wakeups=True)`
once per worker. Both capacities must be positive. They cover operations
through acknowledgment, including completed but unread events. Size receive
capacity for every active stream. The queues bound operation counts.
Published unread SHM has its own lifetime and no new byte limit.

Admission uses `op = (generation, sequence)`. Allocate sequence numbers
starting at one across both directions of the endpoint. Only accepted
admissions advance the counter. Under one submission lock, register the
candidate in the adapter and issue the call. On an exception, resolve
`lookup(op)` before allowing further submissions. An active operation
already belongs to Rust. An absent ID above the admitted high-water mark
has no decision. Never resubmit acknowledged IDs. Fence the endpoint if
the lookup itself is ambiguous. Release the lock before any waits.

| Call | Outcome and ownership |
| --- | --- |
| `try_send(op, stream, stage, key, bytes, deadline, max_attempts)` | Copies the immutable serialized payload. The deadline is an absolute Python `time.monotonic()` value. The attempt count includes the initial send. |
| `authorize_recv(op, stream, key, size, deadline)` | Grants one exact-key receive credit. Pass `None` for unknown size. Use `deadline=None` only if scheduling owns cancellation. |
| `wait_send_space(deadline, stream, generation, key)` | Wait for both capacity and stream availability. Drain any previously accepted sends that hold slots first. |
| `wait_send(op)` | Returns status, withdrawal flag and detail. A result survives late observation. |
| `wait_events(limit=64)` | Returns receive and control events. Each tuple contains op, stream, key, kind, outcome, bytes and detail. Empty after shutdown and event drain. |
| `ack(op)` | Releases an observed result once. A cancelled receive still inside I/O retains its physical credit until that I/O ends. |

Both admission calls return `accepted`, `full`, `busy`, `fenced` or `closed`.
Only `accepted` transfers ownership. Retain `full` and `busy` inputs for
retry. A coalesced `space` control event wakes the bridge on receive credit
release. Recheck waiting registrations after each acknowledgment to cover
an authorization arriving while the previous event is being processed.

The sender rotates eligible stream heads in last-service order. A delayed
retry stalls only its own stream. Sends resolve to `published`, `cancelled`,
`expired`, `attempts_exhausted`, `permanent` or `quarantined`. Receives resolve
to `claimed`, `cancelled`, `expired`, `permanent` or `consumed_error`.
A receive finishing a destructive claim after cancellation or expiry drops
the data and increments `discarded_claims`. Only `claimed` carries bytes.

### Shutdown and reuse

`cancel(stream, generation)` withdraws interest, fences new operations and
prevents retries. Use `retire(stream, generation)` once no old producer can
resubmit. Release an unread publication with `cleanup(stream, generation)`
only after all consumers have finished. Cleanup matches both the recorded
owner and the original physical inode.

`close(timeout=5.0)` takes a relative timeout in seconds. Stop admission,
cancel queued work and let an active send settle within both its original
deadline and the shutdown budget. A worker panic, unresolved publication
or stalled shutdown fences the endpoint and wakes all waiters. The last
worker retains backend resources through physical completion. On
`quarantined`, stop all stages and restart in a fresh scope. Never replay
an uncertain send.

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

## Future runtime responsibilities

These rules describe integration work outside this crate.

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

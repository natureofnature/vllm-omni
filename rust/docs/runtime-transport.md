# Ordered runtime transport contract

`Runtime::new(ShmBackend, send_slots, recv_slots)` continues to use a
single SHM owner for both directions. `Runtime::with_links` accepts two
`Arc<dyn Transport>` handles, so a middle stage can bind distinct sending
and receiving clients. Both constructors use the same sender, receiver
and timer. The runtime remains independent of Python, codec and model
policy. This interface alone does not enable any new deployment backend.

## Publication

`SendBytes` holds the original reference-counted encoder frame. A provider
can clone that reference while its SDK may still access the bytes.
Call the publication callback once when the key becomes discoverable.
The callback records the decision immediately, before bookkeeping or
notifications. A later error cannot roll back publication.

The default transport starts I/O during selection. For a transport
that opts into `deferred_start`, the sole sender reserves a FIFO head
but keeps the decision ready. Its host must call `SendPermit.begin`
exactly once immediately before dispatch. The runtime lock orders
this grant with cancellation, expiry and shutdown. `returned` wakes the
sender after the host stores its result. Waiting uses the same runtime
condition variable as stop and expiry and holds no provider lock.
A revoked permit cannot grant I/O to a later attempt, and publication
without a grant is a protocol fault.

A definite miss or retryable rejection before publication allows the
runtime to retry the head of that stream. Ambiguous errors and a success
return without a callback quarantine the runtime. Generation cleanup
uses the outbound link. Never recycle memory still accessible by the SDK.

## Receive credit

| Start or poll result | Owner action |
| --- | --- |
| Ready bytes | Deliver one event, or discard a late claim |
| Miss or retryable rejection | No outstanding work. The next scan may start a claim |
| Pending | Keep the physical credit and poll the token on subsequent scans |
| Consumed error | Report a terminal failure even when no bytes could be decoded |
| Unknown | Retain or quarantine affected buffers in the provider and report terminal failure |

Only the receive worker owns a pending token. It polls outside the
control mutex and never starts another claim for that key until the
token retires. Cancellation, expiry and shutdown call `abandon` once.
Acknowledging the logical event cannot free a physical credit while
the operation is pending. A terminal poll releases the token. A late
claim increments the discard counter without issuing another event.
An asynchronous provider must bound any quarantine retained beyond
token retirement. Reject fresh work when that bound is reached and
report unresolved SDK resources separately from runtime worker shutdown.

Keep probes, polls, abandonment and interrupt callbacks nonblocking.
The runtime samples a wake generation before scanning. SHM retains its
FIFO wakeups. Other transports can use the timed condition-variable wait.
An interrupt can run under a caller's admission lock and must never attach
to Python. Overlapping interrupts hold shared read access, so each can
advance the generation. Only registration and retirement take exclusive
access. The worker owns the wake target until it unregisters.

## Verification

From the Rust workspace run `cargo test --locked -p omni-connector-runtime`.
The scripted providers exercise delayed completion, independent streams,
failed and duplicate publication reports, cancellation, expiry, credit
reuse, separate links and shutdown with physical operations still alive.
The existing SHM interoperability and replay checks remain required for
changes to this shared runtime.

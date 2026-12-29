# Registered memory control

Build the optional native control plane with
`cargo build --locked --release -p omni-connector-py --features control-zmq -j2`
in the Rust workspace. The default build of the extension and the runtime
excludes ZeroMQ. The feature uses the Rust `zmq` crate and its pinned
`zmq-sys` dependency, which builds vendored libzmq from `zeromq-src`.
The build requires a C++ compiler. The connector core has no new dependencies.
After fetching the locked packages the build can run with `--offline`.

Each producer owns a ROUTER thread. It binds before the endpoint becomes
available and never attaches to Python. A client opens one REQ socket
per operation with zero linger and one absolute deadline for send and receive.
Both ends limit frame size and queued messages per peer. The protocol
assumes trusted peers. Multiparts and additional peers can consume more
memory than a single frame. The request and response carry the same
MessagePack map fields, binary agent metadata and empty routing delimiter
as the Python NIXL connector.

A producer reserves registration capacity before publication. The host
owns the charge throughout registration and physical retirement. The
control table tracks generations and individual claims, keeps acknowledged
claim IDs until their generation retires and accepts an existing reader's
replay during shutdown. Every competing cleanup, replacement and expiry
is ordered with claim admission. A lost reply retains the claim. The last
reader's ACK retires the publication, and cleanup invalidates any matching
preparation still in progress. Deregistration is the SDK host's responsibility.
A key disappearing from the table never proves that its memory is reusable.

Published metadata must contain exactly one matching generation and no
pre-existing claim ID. A completion must identify the exact generation.
Generationless completions never unpin a buffer. A reader without an
explicit generation can first request only the key. This probe never
claims a lease. Native producers respond with the generation or a distinct
absence marker. Python responds with its usual miss marker, allowing the
reader to retry with the legacy wildcard GET. A timeout is inconclusive.

The native producer retains the last 65,536 legacy claim IDs from misses,
completions and abandoned wildcard requests. It refuses delayed wildcard
GETs with those IDs across key reuse. This bounded FIFO never evicts live
claims. Replays older than the FIFO can pin a new publication until the
process exits. Use fresh stream keys and prefer exact generations. Monitor
`legacy_evictions`, `legacy_refused`, `claimed_bytes` and `oldest_claim`
in `Usage`. A reader facing a Python producer must reconcile an unanswered
wildcard GET using the same claim ID and send the returned generation with
its completion. Legacy producers have no equivalent replay history.

Run `cargo test --locked --workspace` and
`cargo test --locked --workspace --all-features`. The optional
`control` suite includes Python wire fixtures, a native loopback test
with a lost reply and a fresh socket, and concurrent claim/expiry tests.
These tests exercise control-plane contracts independently of SDK hardware.

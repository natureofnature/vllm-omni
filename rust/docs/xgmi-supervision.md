# XGMI worker lifetime

This is the Linux process guard for an experimental, three-stage local
MoRI route. Its CPU tests exercise real processes, sockets and signals.
The guard alone cannot enable a device backend. The Python deployment
and the normal process manager keep their existing behavior.

## Admission

Use Linux with pidfd support, Unix sequenced-packet socket pairs and
`/proc` visible in the same PID namespace. The native guard is built
with `--features control-zmq`. A launch needs all of the following.

- A single local controller with a fresh deployment scope.
- Exactly three independently spawned, non-daemon worker processes,
  one local device and one `UniProcExecutor` per stage.
- Thinker, Talker and Code2Wav in that order, with streaming enabled.
- Two explicit native XGMI links and one replica per stage.
  Each tensor, pipeline and data parallel group has size one.

A shared device, distributed launcher, external API-worker attachment or
independent replica restart or in-process fault recovery cannot satisfy this contract. Do not create
descendants that can touch a registered allocation.

Each worker becomes a session leader and sends its own pidfd to the
parent over a private socket. The parent verifies each kernel identity
against a pidfd opened at spawn. Pre-handshake failures are supervised
even if another waiter consumes a child's exit status. Escalation uses
only the retained pidfd. Stage 0 receives handles to stages 2 and 1.
Stage 1 receives the handle to 2. Every worker receives the controller's
pidfd. The Rust guard verifies the parent credentials and duplicates the
handles before acknowledging. Only after all three acknowledgments can
the controller grant engine startup. Environment variables cannot
substitute for those kernel handles.

## Failure and shutdown

The parent registers a high-priority multiprocessing finalizer before
launch. Individual managers delegate shutdown to that group. It stops
the workers, joins stages 2, 1 and 0 in order and records the actual
exit codes. A closed process sentinel is insufficient evidence of exit.

Each worker also owns a Rust thread that runs independently of the GIL.
A stop request, broken control socket, dead parent, importer exit or
termination signal starts the same shutdown path. Each exporter waits
for all importer pidfds to become readable before entering engine
cleanup. Each worker then has six seconds for cooperative cleanup. A
longer ordinary `shutdown_timeout` cannot extend this budget. An
exporter allows each importer seven
seconds before requesting a forced stop through its pidfd. It cannot
exit until the kernel reports that all its importers have terminated.
On a stuck interpreter the guard exits the worker process directly.
The parent also enforces the ordering during escalation. An importer
that cannot be stopped deliberately holds the upstream workers alive.
Investigate and retire the entire group before a fresh launch.

The pinned MoRI [XGMI implementation](https://github.com/ROCm/mori/blob/06bfcfcb2788a23c62bbeea17844628b3a3fbf73/src/io/xgmi/backend_impl.cpp#L1118-L1171)
logs a failed HIP IPC close but does not return that status. An
acknowledgment or a clean SDK return cannot prove that a mapping closed.
An exporter crash, out-of-memory kill or whole-group forced termination
can violate the exit order. Treat these as a failed deployment. Whether
driver cleanup after process exit actually stops every device operation
requires verification on ROCm hardware.

## Verification

Run `pytest tests/engine/test_xgmi_launch.py` with the extension on the
Python path. The isolated process harness exercises partial spawn,
controller loss before and after authorization, inherited sockets,
signals, early exporter death, stalled Python execution, a stopped
importer, simulated signal refusal and normal interpreter finalization.
The process-manager test uses the stage entrypoint, signal handling,
shutdown path and engine busy loop with model operations stubbed.
No test establishes accelerator performance or DMA safety.

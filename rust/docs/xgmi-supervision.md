# Supervised MoRI XGMI transfers

This experimental profile runs receiver-initiated READs in a local
three-stage Omni pipeline. The tests use CPU doubles for Torch device
memory, HIP and MoRI, with real Linux processes, sockets and signals.
No ROCm device, hardware IPC cleanup, concurrent GPU engine support,
GIL behavior or performance has been verified. The original deploy YAML
and the Python backend keep their existing behavior.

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

Direct endpoints, KV, diffusion, shared devices, distributed launchers,
external API-worker attachment, independent replica restart and in-process
fault recovery cannot satisfy this contract. Do not create descendants
that can touch a registered allocation.

For isolated development, set `VLLM_OMNI_CONNECTOR_BACKEND=rust_full`
and pass [the separate deployment](../examples/qwen3_omni_moe_mori_xgmi.yaml)
as `--deploy-config`. Each of its two links requires `experimental_read: true`,
`backend_type: xgmi`, `protocol: xgmi` and explicit loopback contacts.
The controller identifies the devices, while every rank sees only its
own `cuda:0`. Only the local control messages go through TCP.
The example binds ports 50051 and 50052. The middle rank owns two
separate engines and two registered 512 MiB arenas.

Provision independent, fresh 32-byte secrets for
`VLLM_OMNI_READ_KEY_FEATURES` and `VLLM_OMNI_READ_KEY_AUDIO` as 64 hex
characters each. Follow the [READ trust and credential requirements](device-read.md).
Use the pinned MoRI Python sources from that profile. Supply
`OMNI_XGMI_MORI_VERSION` and the exact library SHA-256 digests from a
trusted manifest through `OMNI_XGMI_PYBINDS_SHA256`,
`OMNI_XGMI_APPLICATION_SHA256`, `OMNI_XGMI_IO_SHA256` and
`OMNI_XGMI_HIP_SHA256`. Leave `MORI_NODE_ID`,
`MORI_IO_XGMI_SCATTER_GATHER_THRESHOLD` and `MORI_DISABLE_AUTO_XGMI` unset.
There is no automatic selection of a different transport.

Each worker becomes a session leader and sends its own pidfd to the
parent over a private socket. The parent verifies each kernel identity
against a pidfd opened at spawn. Pre-handshake failures are supervised
even if another waiter consumes a child's exit status. Escalation uses
only the retained pidfd. Stage 0 receives handles to stages 2 and 1.
Stage 1 receives the handle to 2. Every worker receives the controller's
pidfd. The Rust guard verifies the parent credentials and duplicates the
handles before acknowledging. Only after all three acknowledgments can
the controller grant engine startup. The grant binds the verified
stage PIDs. One ordered endpoint may open under that grant. Environment
variables cannot substitute for those kernel handles.

## Registration and delivery

The exact [MoRI wrapper](https://github.com/ROCm/mori/blob/06bfcfcb2788a23c62bbeea17844628b3a3fbf73/python/mori/io/engine.py#L85-L110)
and mapped libraries are checked before registration. Rust calls
`IOEngine._engine.CreateBackend(XGMI, ...)` via the pinned binding to
avoid optional JIT code and implicit RDMA selection. This profile requires
an engine port of zero and rejects the RDMA fallback sentinel.
The [pinned Python binding](https://github.com/ROCm/mori/blob/06bfcfcb2788a23c62bbeea17844628b3a3fbf73/src/pybind/pybind_io.cpp#L182-L233)
defines the engine PID, node ID, hostname and incarnation, the memory
bus ID and IPC handle, and the bounded `WaitFor` operation. These checks
use source evidence and CPU doubles. The target wheel has not been run.

Each pool must own a complete, non-expandable accelerator allocation.
It must be larger than 10 MiB and a multiple of 2 MiB. The native Torch
allocator snapshot must show one active block covering the segment.
Rust checks the base and exact size with
[HIP 7.2 hipMemGetAddressRange](https://github.com/ROCm/hip/blob/rocm-7.2.0/include/hip/hip_runtime_api.h#L5761)
through `ctypes`, opening the single verified mapped `libamdhip64.so`
with `RTLD_NOLOAD`. The Torch HIP version must be in the 7.2 family.
Numeric build and source revision suffixes such as `7.2.26015-abc`
are allowed. The exact mapped library digest remains mandatory.
Any ambiguous mapping or failed query refuses
registration. The complete allocation is zeroed before registration.

Only an authenticated claim can expose the sender's descriptor.
The receiving pool stays private. Both sides check engine and memory
keys, the boot ID and hostname, the supervised PID, the descriptor
incarnation, bus identity and a nonempty 64-byte IPC handle. A remote
engine key cannot name any local engine. Peer identity and registration
stay fixed for the life of the link. The receiver calls `batch_read`
with checked offsets and polls [WaitFor](https://github.com/ROCm/mori/blob/06bfcfcb2788a23c62bbeea17844628b3a3fbf73/include/mori/io/common.hpp#L249-L285)
against the read deadline. A remaining budget under one millisecond
uses `WaitFor(0)`, which polls once. A success first observed after
expiry quarantines the lane just like a timeout. After submission only a successful transfer,
guard checks and verified bytes permit RELEASE. A failed or ambiguous
operation keeps the registration and source claim in quarantine through
exit. The worker does not call potentially blocking deregistration on
that lane.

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
Before any claim, shutdown can release the arena. At the first positive
claim the sender latches exposure before replying. From then on the
exporter keeps the engine and allocation alive through process exit,
even after a lost reply, RELEASE, early worker cleanup or SDK teardown
elsewhere. Once the threads join, a healthy exporter returns
`retained_until_exit` from `Endpoint.close()`. The outbound provider's
`transfer` report includes `retained_until_exit`, `retained_bytes` and
`drained=false`. A quarantined owner still reports its fault.
The `rust_full` worker accepts this retained state after joining the
worker threads. The separate SHM-only `Runtime` keeps its original
close results.
An exporter crash, out-of-memory kill or whole-group forced termination
can violate the exit order. Treat these as a failed deployment. Whether
driver cleanup after process exit actually stops every device operation
requires verification on ROCm hardware.

## Verification

Run `pytest tests/engine/test_xgmi_launch.py tests/distributed/omni_connectors/test_xgmi_device.py`
with the extension on the
Python path. The isolated process harness exercises partial spawn,
controller loss before and after authorization, inherited sockets,
signals, early exporter death, stalled Python execution, a stopped
importer, simulated signal refusal and normal interpreter finalization.
The process-manager test uses the stage entrypoint, signal handling,
shutdown path and engine busy loop with model operations stubbed.
No test establishes accelerator performance or DMA safety.

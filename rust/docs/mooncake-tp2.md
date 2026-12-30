# Local Hunyuan KV transfers with two ranks per stage

This opt-in experiment uses the native KV session and the
[Mooncake CPU TCP profile](mooncake-transfer.md). The
[separate deployment](../examples/hunyuan_image_3_moe_mooncake_tp2.yaml)
keeps two local tensor-parallel ranks for the AR model and two for the
diffusion model. Each process owns one registered CPU arena and one
Transfer Engine. Rank 0 sends only to rank 0, and rank 1 only to rank 1.
The stock RDMA deployment remains unchanged and is rejected by Rust.

## Configure a local comparison

Use the exact SDK, library pins, Linux host and `control-zmq` build
from the CPU TCP profile. Set `VLLM_OMNI_CONNECTOR_BACKEND=rust_full`
and `MC_FORCE_TCP=1` before spawning ranks. Leave `MC_USE_TENT`
unset. Leave `MC_TCP_PROTO` unset or set it to `2`. All four processes
must share a trusted loopback network namespace. The peer exchange
detects stale or crossed contacts but provides no authentication.
Use a fresh deployment scope and restart the cohort together.

Supply the checkpoint's effective KV dimensions through these variables
when selecting the example with `--deploy-config`.

| Variable | Value per rank |
| --- | --- |
| `OMNI_MC_TP_LAYERS` | Number of K/V layer pairs |
| `OMNI_MC_TP_HEADS` | Local KV head count after tensor parallel partitioning |
| `OMNI_MC_TP_HEAD_DIM` | Elements in one head |
| `OMNI_MC_TP_DTYPE` | `bfloat16`, `float16` or `float32` |
| `OMNI_MC_TP_MAX_TOKENS` | Maximum prefix tokens per request |
| `OMNI_MC_TP_POOL_BYTES` | Page-aligned registered CPU pool size |

Allow at least `2 × layers × heads × head_dim × max_tokens × element_bytes`
per in-flight prefix in each pool. The startup check reserves an
additional 64 KiB allowance for the header and two guard pages for one
prefix. Leave headroom for custom metadata, multiple transfers and
alignment. Every actual packed frame must fit the bounded pool.
Both sides verify every tensor against layout version 1, including the
token count. The AR runner supplies a dense list of caches on the
runner device. Set the layer count to the number of these cache
tensors. A missing layer or a placeholder fails validation.
Async prefetch, pipeline parallelism, CFG or sequence
parallel groups, stage payloads, replicas and TP resharding are disabled
for this profile. The one-rank stage and ordered payload paths are unchanged.

## Contacts and transfer lifetime

Projection validates the entire port set before opening a listener.
For source stage zero, sender ports are `zmq_port + 100 + 16 × rank`
and callback ports are `receiver_zmq_port + 16 × rank`. The example
therefore uses 50151 and 50167 for publication, and 50351 and 50367
for callbacks. The base declaration is never mutated.

Before authorizing any peer, the controller resolves both stage
declarations through the worker's native port and layout rules. It
compares the expected contact and transport identity to each of the
four live reports without opening a local endpoint or loading the SDK.
The transport identity covers scope, stages, rank count, replica,
protocol, both contacts, pool settings and the declared layout.
The per-rank control handshake additionally binds rank and the two
live engine incarnations. A request cannot supply a replacement address.
The native stream ticket identifies a request generation. The two senders
validate and vote on each prefix before either publishes its shard. If a
publication fails, the final cohort vote prevents handoff. Each successful
sender can withdraw its own unclaimed offer, even from a one-slot pool.
The check matches the physical key, producer and generation under the same
lock used to accept a pull. A delayed rollback cannot affect a replacement.
The same rule applies when an unused request is released.

After a pull is accepted, only the transfer protocol can release the buffer.
A late or ambiguous write keeps the affected memory in quarantine under the
same rules as a single pair. Both receivers vote before reading and after
validation to prevent adoption of a partial prefix. These sender votes are
specific to paired Hunyuan TP2. Other registered READ cache endpoints require
a single rank per stage and retain their own claim and release protocol.

As on a direct endpoint, `puts` and `bytes_transferred` count successful
publications and packed payload bytes. Rejecting a put adds neither.
Withdrawing an unused offer releases the arena charge. It does not undo
its historical publication. Use the separate WRITE and receiver verification
counters to track actual transfers.

## Verification boundary

`pytest tests/worker/test_rust_request_mooncake.py` runs the real
controller and worker request path with CPU tensors, local sockets and
a Transfer Engine double. It checks rank isolation, refusal before
authorization, layout and vote failures, integrity errors and late writes.
These tests establish neither GPU performance nor RDMA behavior.
Measure a real checkpoint and the complete generation separately before
drawing any end-to-end performance conclusion.

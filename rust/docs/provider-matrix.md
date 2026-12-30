# Choosing a Rust connector

Python is the default. Configure the worker path before launching the stages.

- For a **direct endpoint**, set `implementation: rust` in the connector's
  `extra`. The [factory] creates `_omni_shm.NativeEndpoint`. This setting
  alone keeps the Python key-value (KV) manager. The `python`, `python_batch`
  and `rust_helper` workers reject native endpoints on their payload edges.
- To select **native worker, KV and diffusion processing**, set
  `VLLM_OMNI_CONNECTOR_BACKEND=rust_full`.
  Declare the actual edges with `input_connectors` or `output_connectors`.
  The loader selects native providers and rejects an explicit Python
  implementation. The [worker graph] determines which edges need transport.
  Engine-only handoffs create no worker endpoint. The loader supplies a
  deployment scope and projects the [ordered links] for each stage.
- For a **shared memory (SHM) comparison**, select the [ordered SHM adapter]
  with `VLLM_OMNI_CONNECTOR_BACKEND=rust`. It keeps Python payload processing.
  Use a scoped `SharedMemoryConnector` on a non-duplex graph with one
  replica, one tensor rank and one pipeline rank per stage.

[Build the extension] for every process. Add `--features control-zmq` to the
Cargo build for NIXL and all three Transfer Engine classes. Python still
launches workers, schedules requests and runs the model. The [Rust provider]
calls vendor SDKs through Python when needed. Native code also uses Python
APIs for Torch and process groups.

## Provider support

The ordered column covers model runner v2 (MRv2) with `rust_full`. TP1
and TP2 mean one and two tensor-parallel ranks per stage. The
[KV adapter] can open a standalone [KV session] or transfer a prefix from
an autoregressive stage to a verified diffusion request. The last column
covers separate [diffusion stage payloads] such as embeddings and latents.

| Provider class | Direct factory endpoint | Ordered MRv2 | Native KV | Diffusion stage payloads |
| --- | --- | --- | --- | --- |
| [`SharedMemoryConnector`][shm] | Linux, locked or atomic, scoped or legacy | Scoped locked or atomic | Standalone and verified request prefixes | Wan and MiniMax H3 |
| [`MooncakeStoreConnector`][stores] | Mooncake Store SDK and running service | [Ordered Store links][links] | Standalone and opt-in TP1 request prefixes | Wan and H3 with matching Store peers |
| [`YuanrongConnector`][stores] | Yuanrong KV client and running service | [Ordered Store links][links] | Standalone and opt-in TP1 request prefixes | Wan and H3 with matching Store peers |
| [`NixlConnector`][nixl] | vLLM NIXL agent and compatible SDK | [Ordered NIXL links][ordered-nixl] | Standalone and verified request prefixes with rank-specific contacts | Wan and H3 |
| [`MooncakeTransferEngineConnector`][mc] | Pinned CPU TCP pair | Fixed peers, one engine per rank | One-way TP1 or matching-rank [Hunyuan TP2][tp2] | Standalone TP1 pair only. Wan and H3 reject it |
| [`MoriTransferEngineConnector`][read] | Experimental ROCm RDMA read | Single-rank RDMA read or [supervised XGMI][xgmi] | Standalone single-rank RDMA read only | Unsupported |
| [`YuanrongTransferEngineConnector`][read] | Experimental Ascend read | Single-rank Ascend read | Standalone single-rank read only | Unsupported |

## Deployment choices

| Deployment | Selection and limits |
| --- | --- |
| [Qwen3-Omni][qwen] on one Linux host | Use the same SHM namespace and publication mode on all stages. `atomic_chunk_shm: true` requires anonymous tmpfs files and links through `/proc/self/fd`. |
| [Alpamayo2 Edge][alp] and Super | The shipped request edge uses NIXL with a KV prefix per sample. The edge creates no second ordered worker endpoint. |
| [Bagel][bagel] and Bagel Think | The shipped request edge uses SHM for the parent and any classifier-free guidance branches. |
| All four Alpamayo2 and Bagel variants above | To use a Store, select the same named Store on both stages and supply [`experimental_store_cache` limits][cache]. Disable KV prefetch and use a dedicated loopback service with one rank and replica per stage. |
| [Wan 2.2 EG][wan] and EGD | Choose SHM or the corresponding `_nixl` deployment. EGD carries conditioning and latents on separate edges. |
| [MiniMax H3 disaggregated][h3] and Turbo | The autoregressive leader publishes one terminal encoder frame for the diffusion leader. The `_nixl` variants use the verified sender address. The decode variants pass latents inline. |
| [Hunyuan Image 3 MoE][hunyuan] | The shipped CUDA and NPU selections request Mooncake RDMA and fail native startup. The XPU override selects SHM and lacks hardware validation. You can configure explicit SHM or NIXL cache edges. The [CPU TCP example][tp2-example] needs four local processes and per-rank KV dimensions. |
| [Qwen3-Omni with MoRI][stock-mori] | The shipped `host: auto` declaration shared by both edges fails native startup. The [XGMI example][xgmi-example] requires two separately authorized links, Linux pidfds and three supervised local workers on distinct devices. |

## Provider requirements and evidence

These functional checks ran on separate development builds. Validate the
intended model, SDK, platform and topology together before drawing any
performance or availability conclusions.

- **Linux SHM** process tests cover real shared memory, visibility,
  wakeups, publication and cleanup. A platform that overrides the SHM
  implementation needs its own native support.
- Disposable **Mooncake Store 0.3.14** and **Yuanrong 0.10.1** services
  handled synthetic CPU BF16 KV tensors through the Alpamayo and Bagel
  policies. Each of eight cases transferred five keys and 15,515 bytes.
  Four cases observed a miss followed by a same-key hit. In the other four,
  the final single-key read succeeded after the sender exited cleanly
  while the service stayed up. This check used no model weights. The
  Python reference uses the legacy Yuanrong API and provides no 0.10.1
  performance baseline here.
  Store reads leave objects in the service. Eviction can remove them
  before the request TTL expires. Tear down the isolated service to
  reclaim retained objects.
- Direct **NIXL** transfers ran between two local CUDA devices over UCX
  with loopback and CUDA copy enabled. This gives no RDMA qualification.
  Ordered links need a nonzero `zmq_port` base and verify the bound peer.
  Use single-use keys with legacy peers. For unversioned descriptors, keep
  source memory registered until the read physically completes.
- Local **Mooncake Transfer Engine** tests used the pinned 0.3.14 SDK,
  `MC_FORCE_TCP=1`, `protocol: tcp` and a CPU pool. The Hunyuan profile
  used four ranks with synthetic KV. Follow the [library checks][mc] before
  launching. GPU registration, cross-host transfer and RDMA remain unqualified.
- For **MoRI and Yuanrong Transfer Engine**, set `experimental_read: true` and
  provision distinct per-edge credentials and the exact [SDK pins][read].
  Run a supervised rank at each end. XGMI additionally requires the local
  worker launcher and its process-lifetime checks.
  MoRI `protocol: rdma` needs ROCm Torch and `amd_mori`. Yuanrong
  `protocol: ascend` needs Torch NPU, CANN/HIXL and the pinned 0.10.1
  binding. CPU doubles cover the device APIs. The [XGMI tests][guard-tests]
  also use real Linux processes. ROCm and Ascend hardware remain unverified.

[factory]: ../../vllm_omni/distributed/omni_connectors/factory.py
[ordered links]: ../../vllm_omni/distributed/omni_connectors/utils/ordered.py
[Rust provider]: ../crates/omni-connector-py/src/provider/mod.rs
[KV adapter]: ../../vllm_omni/distributed/omni_connectors/native_kv.py
[worker graph]: ../../vllm_omni/distributed/omni_connectors/utils/topology.py
[ordered SHM adapter]: worker-adapter.md
[Build the extension]: native-shm.md#build-and-verify
[KV session]: ../crates/omni-connector-py/src/kv/session/mod.rs
[diffusion stage payloads]: diffusion-stage.md
[shm]: native-endpoints.md#linux-shared-memory
[stores]: native-endpoints.md#key-value-stores
[links]: ordered-store-links.md
[cache]: native-endpoints.md#experimental-store-request-kv-caches
[nixl]: registered-memory.md#native-nixl-endpoints
[ordered-nixl]: registered-memory.md#ordered-nixl-worker-links
[mc]: mooncake-transfer.md
[tp2]: mooncake-tp2.md
[tp2-example]: ../examples/hunyuan_image_3_moe_mooncake_tp2.yaml
[read]: device-read.md
[xgmi]: xgmi-supervision.md
[xgmi-example]: ../examples/qwen3_omni_moe_mori_xgmi.yaml
[guard-tests]: ../../tests/engine/test_xgmi_launch.py
[qwen]: ../../vllm_omni/deploy/qwen3_omni_moe.yaml
[alp]: ../../vllm_omni/deploy/alpamayo2_edge.yaml
[bagel]: ../../vllm_omni/deploy/bagel.yaml
[wan]: ../../vllm_omni/deploy/wan2_2_eg.yaml
[h3]: ../../vllm_omni/deploy/minimax_h3_disaggregated.yaml
[hunyuan]: ../../vllm_omni/deploy/hunyuan_image_3_moe.yaml
[stock-mori]: ../../vllm_omni/deploy/qwen3_omni_moe_mori_intranode.yaml

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Startup reports and physical bindings for native diffusion edges."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from vllm_omni.distributed.omni_connectors.utils.kv_utils import get_omni_replica_id

if TYPE_CHECKING:
    from vllm_omni.engine.messages import NextStageInputMessage
    from vllm_omni.engine.orchestrator import OrchestratorRequestState
    from vllm_omni.engine.stage_client import DiffusionSubmitKwargs
    from vllm_omni.engine.stage_pool import StagePool
    from vllm_omni.engine.worker_stream import WorkerStream


def rank_coverage(worker: Any) -> dict[str, Any]:
    """Inspect the installed session, including ranks without an I/O endpoint."""
    from vllm_omni.worker.rust_full import _digest, _extension, enabled

    native = _extension()
    model = worker.model_runner
    cfg = worker.od_config
    transfer = getattr(model, "_native_stage_transfer", None)
    if (
        not enabled()
        or type(transfer) is not native.StageTransfer
        or type(getattr(model, "kv_transfer_manager", None)) is not native.KVTransfer
    ):
        raise RuntimeError("missing native diffusion stage transfer")
    deployment = transfer.deployment()
    connector = (cfg.omni_kv_config or {}).get("connector_config") or {}
    rank, size = int(worker.rank), int(cfg.num_gpus)
    if size > 1:
        from vllm_omni.diffusion.distributed.parallel_state import get_world_group

        group = get_world_group()
        if int(group.rank) != rank or list(group.ranks) != list(range(size)):
            raise RuntimeError("unexpected diffusion world membership")
    if deployment["active"] and (deployment["world_size"] != size or deployment["rank"] != rank):
        raise RuntimeError("native diffusion rank disagrees with the worker world")
    request = {}
    graph = getattr(cfg, "_native_request_graph", None)
    if graph is not None:
        edge = native.RequestEdge.resolve(graph)
        if (
            edge is None
            or edge.target != cfg.model_stage
            or edge.target_tp != size
            or (model.kv_transfer_manager.connector is not None) != edge.cache
            or model.kv_transfer_manager.config.need_recv_cache is not edge.cache
            or model.kv_transfer_manager.config.need_send_cache
            or (edge.image_priors and (cfg.max_num_seqs != 1 or cfg.enable_prefix_caching))
        ):
            raise RuntimeError("Native diffusion request deployment mismatch")
        request = {"edge": edge.signature, "cache": model.kv_transfer_manager.request_report()}
    return {
        **request,
        "rank": rank,
        "size": size,
        "stage": int(cfg.stage_id),
        "model_stage": cfg.model_stage,
        "replica_id": get_omni_replica_id(),
        "extension_sha256": _digest(native),
        "transfer_abi": native.STAGE_TRANSFER_API_VERSION,
        "policy_abi": native.POLICY_API_VERSION,
        "provider_abi": native.RUNTIME_PROVIDER_API_VERSION,
        "atomic": bool(connector.get("atomic_chunk_shm")),
        "deployment": deployment,
        "stats": transfer.stats(),
    }


def _prepare_frame(frame: bytes) -> Any:
    from vllm_omni.worker.rust_full import _extension

    return _extension().StageTransfer._prepare_worker_frame(frame)


async def _prepare_offloop(fn: Any, *args: Any) -> Any:
    job = asyncio.get_running_loop().run_in_executor(None, fn, *args)
    try:
        return await asyncio.shield(job)
    except asyncio.CancelledError:
        # The executor cannot cancel a running decoder. Join its one
        # invocation before releasing the admission or interpreter.
        while not job.done():
            with suppress(Exception, asyncio.CancelledError):
                await asyncio.shield(job)
        with suppress(Exception, asyncio.CancelledError):
            job.result()
        raise
    except (ValueError, TypeError, KeyError, RuntimeError, OverflowError, IndexError, AttributeError, OSError) as exc:
        raise ValueError(f"invalid external diffusion data: {exc}") from exc


async def _prepare_glm(fn: Any, *args: Any) -> Any:
    # Pillow can open a PNG successfully and raise SyntaxError on a
    # malformed later chunk only when the image is copied or decoded.
    try:
        return await _prepare_offloop(fn, *args)
    except SyntaxError as exc:
        raise ValueError("invalid GLM image data") from exc


@dataclass(frozen=True)
class _PreparedImage:
    source: Any
    original: Any
    sampling: Any
    record: bytes
    value: Any


@dataclass(frozen=True)
class DiffusionBinding:
    """Admission authority owned by a verified local pool, never by a prompt."""

    stage: int
    inputs: tuple[str, ...]
    optional: tuple[str, ...]
    outputs: tuple[str, ...]
    worker_origin: bytes | None
    request_edge: Any = None
    cache_identity: str | None = None
    cache_contact: tuple[str, int] | None = None
    cache_store: tuple[str, str, str, int] | None = None

    @property
    def request_signature(self) -> str | None:
        return self.request_edge.signature if self.request_edge is not None else None

    def _worker_handoff(
        self,
        prompt: Any,
        request: str,
        stream: WorkerStream,
        prepared: Any = None,
    ) -> tuple[Any, DiffusionSubmitKwargs]:
        from vllm_omni.worker.rust_full import _extension

        if stream.owner != request or stream.sample or stream.suffix or not self.worker_origin:
            raise ValueError("unbound diffusion worker admission")
        staged, receipt = _extension().StageTransfer._worker_input(
            prompt,
            request,
            stream.wire,
            (self.stage - 1, self.stage, 0, 0),
            self.worker_origin,
            prepared,
        )
        submit: DiffusionSubmitKwargs = {"stage_payload_receipt": receipt}
        if prepared is not None:
            submit["payload_sender_info"] = prepared.data
        return staged, submit

    def forward(
        self,
        source: StagePool,
        replica: int | None,
        request: str,
        state: OrchestratorRequestState,
        output: Any,
        prompt: Any,
        companions: dict[str, str] | None = None,
    ) -> tuple[Any, DiffusionSubmitKwargs]:
        """Forward only evidence issued by the verified source of this edge."""
        from vllm_omni.engine.errors import NativeKVHandoffError
        from vllm_omni.engine.worker_stream import WorkerStream

        if source.stage_id != self.stage - 1 or replica not in (0, None):
            raise NativeKVHandoffError("unexpected native diffusion source or prompt")
        if self.cache_identity is not None:
            from vllm_omni.worker.rust_request import cache_handoff

            try:
                return prompt, cache_handoff(self, source, request, state, output, prompt, companions or {})
            except (ValueError, TypeError, RuntimeError, KeyError, AttributeError, OverflowError) as exc:
                raise NativeKVHandoffError(str(exc)) from exc
        if not isinstance(prompt, dict):
            raise NativeKVHandoffError("unexpected native diffusion source or prompt")
        yielded = state.yield_stage_id == source.stage_id
        if self.worker_origin is not None:
            if yielded:
                frame = source.returned_stage_payload(request)
                if not frame:
                    raise NativeKVHandoffError("native worker did not return a self-contained stage payload")
                return prompt, {"payload_sender_info": frame}
            streams = source._admission_streams(request, state)
            if len(streams) != 1 or not isinstance(streams[0], WorkerStream):
                raise NativeKVHandoffError("missing native worker stream for diffusion")
            try:
                return self._worker_handoff(prompt, request, streams[0])
            except (ValueError, TypeError, RuntimeError) as exc:
                raise NativeKVHandoffError(str(exc)) from exc
        receipt = getattr(output, "stage_payload_receipt", None)
        if yielded or not self.inputs:
            if receipt is not None or "_stage_payload_transfer" in prompt or "_stage_receipt_transfer" in prompt:
                raise NativeKVHandoffError("unexpected connector authority on an inline diffusion edge")
            return prompt, {}
        if type(receipt) is not bytes or not receipt:
            raise NativeKVHandoffError("lost native diffusion stage receipt")
        return prompt, {"stage_payload_receipt": receipt}

    @property
    def image_priors(self) -> bool:
        return self.request_edge is not None and self.request_edge.image_priors

    async def prepare_images(
        self, source: StagePool, request: str, state: OrchestratorRequestState, prompt: Any
    ) -> bytes | None:
        from vllm_omni.engine.worker_stream import WorkerStream

        streams = source._admission_streams(request, state)
        if len(streams) != 1 or not isinstance(streams[0], WorkerStream) or streams[0].owner != request:
            raise ValueError("missing GLM image admission")
        original = state.prompt
        record = await _prepare_glm(
            self.request_edge.prepare_prompt,
            prompt,
            original,
            streams[0].wire,
            state.sampling_params_list[self.stage],
            request if state.yield_stage_id == source.stage_id else None,
        )
        if state.prompt is not original or source._admission_streams(request, state) != streams:
            raise ValueError("GLM source changed while preparing its handoff")
        return record

    def _external_frame(self, msg: NextStageInputMessage) -> bytes | None:
        if self.cache_identity is not None:
            raise ValueError("external stage input cannot authorize native KV reads")
        submit = msg.submit_kwargs or {}
        worker = self.worker_origin is not None
        frame = submit.get("payload_sender_info")
        if (
            msg.source_stage_id != self.stage - 1
            or set(submit) != ({"payload_sender_info"} if worker else set())
            or (worker and (type(frame) is not bytes or not frame))
            or len(msg.requests) != 1
            or type(msg.requests[0]) is not dict
        ):
            raise ValueError("a native external diffusion handoff requires self-contained data")
        return frame if isinstance(frame, bytes) else None

    async def prepare_worker(self, msg: NextStageInputMessage) -> Any:
        """No stream or provider capability crosses to the preparation thread."""
        frame = self._external_frame(msg)
        if self.image_priors:
            from vllm_omni.worker.rust_full import _extension

            original, source, record, sampling = (
                msg.prompt,
                msg.requests[0],
                msg.native_source_record,
                msg.sampling_params_list[self.stage],
            )
            if self.inputs or self.worker_origin is not None or original is None or record is None:
                raise ValueError("missing or conflicting GLM source record")

            def check() -> Any:
                staged, receipt = _extension().StageTransfer._external_input(
                    source, msg.request_id, self.stage, (), (), None, original
                )
                if receipt is not None:
                    raise ValueError("unexpected connector receipt on GLM input")
                return self.request_edge.resume_prompt(staged, original, sampling, record)

            return _PreparedImage(source, original, sampling, record, await _prepare_glm(check))
        if frame is None:
            raise ValueError("missing external diffusion worker frame")
        return await _prepare_offloop(_prepare_frame, frame)

    def admit_external(
        self,
        msg: NextStageInputMessage,
        stream: WorkerStream,
        prepared: Any = None,
    ) -> tuple[Any, DiffusionSubmitKwargs]:
        """A public run() can return only data. Mint a new admission after validation."""
        from vllm_omni.worker.rust_full import _extension

        frame = self._external_frame(msg)
        if self.image_priors:
            if (
                not isinstance(prepared, _PreparedImage)
                or prepared.record != msg.native_source_record
                or prepared.source is not msg.requests[0]
                or prepared.original is not msg.prompt
                or prepared.sampling is not msg.sampling_params_list[self.stage]
            ):
                raise ValueError("GLM source changed during validation")
            return prepared.value, {}
        if msg.native_source_record is not None:
            raise ValueError("unexpected GLM source record")
        if frame is not (prepared.data if prepared is not None else None):
            raise ValueError("external worker payload changed during preparation")
        try:
            staged, receipt = _extension().StageTransfer._external_input(
                msg.requests[0],
                msg.request_id,
                self.stage,
                self.inputs,
                self.optional,
                prepared,
                msg.prompt,
            )
            if prepared is not None:
                return self._worker_handoff(staged, msg.request_id, stream, prepared)
            if receipt is None:
                if self.inputs:
                    raise ValueError("no diffusion inputs were returned")
                return staged, {}
            return staged, {"stage_payload_receipt": receipt}
        except (ValueError, TypeError, KeyError, IndexError, AttributeError, RuntimeError, OverflowError) as exc:
            raise ValueError(f"invalid external diffusion data: {exc}") from exc


def _rows(reply: Any, size: int) -> list[dict[str, Any]]:
    if not isinstance(reply, list) or len(reply) != 1 or not isinstance(reply[0], dict):
        raise RuntimeError("Missing native diffusion worker RPC reply")
    rows = reply[0].get("worker_reports")
    if not isinstance(rows, list) or len(rows) != size or size < 1:
        raise RuntimeError("Incomplete diffusion rank reports")
    ranks = set(range(size))
    for row in rows:
        rank = row.get("rank") if isinstance(row, dict) else None
        if type(rank) is not int or rank not in ranks:
            raise RuntimeError("Invalid or duplicate diffusion rank")
        ranks.remove(rank)
    return sorted(rows, key=lambda r: r["rank"])


def _deployment(stage: Any, rank: int, request: Any = None) -> dict[str, Any]:
    from vllm_omni.distributed.omni_connectors.utils.ordered import SHM, STORES

    topology = stage.stage_pipeline_config
    config = stage.connector_config.omni_kv_config or {}
    spec = config.get("connector_config") or {}
    index = stage.stage_id
    size = int(stage.parallel_config.world_size)
    active = bool(spec)
    if request is not None and active != request.cache:
        raise ValueError("Unexpected or missing cache provider on a request edge")
    inputs = list(topology.stage_input_payload_keys)
    outputs = list(topology.stage_output_payload_keys)
    if (inputs or outputs) and (not active or not spec.get("wakeup_scope")):
        raise ValueError(f"Missing scoped native provider for diffusion stage {index}")
    # This verifier covers the deployed mixed handoffs only. The standalone
    # paired KV/payload service uses a distinct two-contact protocol.
    if (inputs or outputs) and spec.get("type") not in {SHM, *STORES, "NixlConnector"}:
        raise ValueError(f"Unverified native diffusion provider at stage {index}")
    return {
        "stage": index,
        "rank": rank if active else 0,
        "world_size": size if active else 1,
        "ranks": list(range(size if active else 1)),
        "inputs": inputs,
        "outputs": outputs,
        "optional": sorted(topology.stage_input_optional_payload_keys),
        "active": active,
        "endpoint": active and (rank == 0 or (request is not None and request.cache)),
        "provider": spec.get("type"),
        "scope": spec.get("wakeup_scope"),
        "source": index - 1 if inputs or (request is not None and config.get("engine_input_source")) else None,
        "target": index + 1 if outputs else None,
    }


def _check_diffusion_worker(
    stage: Any, reports: Any, digest: str, native: Any, request: Any = None
) -> list[dict[str, Any]]:
    from vllm_omni.distributed.omni_connectors.utils.topology import same_topology

    width = int(stage.parallel_config.world_size)
    rows = _rows(reports, width)
    spec = (stage.connector_config.omni_kv_config or {}).get("connector_config") or {}
    for rank, row in enumerate(rows):
        deployment = row.get("deployment")
        stats = row.get("stats")
        if not isinstance(deployment, dict) or type(deployment.get("authorized")) is not bool:
            raise RuntimeError("Missing diffusion endpoint ownership report")
        if row.get("edge") != (request.signature if request is not None else None):
            raise RuntimeError("Mismatched diffusion request edge")
        expected = _deployment(stage, rank, request)
        expected["authorized"] = deployment["authorized"]
        for edge, field in (("source", "inbound_identity"), ("target", "outbound_identity")):
            required = rank == 0 and expected["endpoint"] and expected[edge] is not None
            identity = deployment.get(field)
            if required and (
                not isinstance(identity, str)
                or len(identity) != 64
                or any(c not in "0123456789abcdef" for c in identity)
            ):
                raise RuntimeError("Missing diffusion provider identity")
            expected[field] = identity if required else None
        if (
            row.get("stage") != stage.stage_id
            or row.get("size") != width
            or row.get("model_stage") != stage.model_stage
            or row.get("replica_id") != 0
            or row.get("extension_sha256") != digest
            or row.get("transfer_abi") != native.STAGE_TRANSFER_API_VERSION
            or row.get("policy_abi") != native.POLICY_API_VERSION
            or row.get("provider_abi") != native.RUNTIME_PROVIDER_API_VERSION
            or row.get("atomic") is not bool(spec.get("atomic_chunk_shm"))
            or not isinstance(stats, dict)
            or any(stats.get(key) != 0 for key in ("errors", "active", "failed", "fenced", "uncertain"))
            or not same_topology(deployment, expected)
        ):
            raise RuntimeError(f"Invalid native diffusion stage {stage.stage_id} rank {rank}")
    return rows


async def _seal(pool: Any, index: int, before: list[dict[str, Any]], sender: dict[str, Any]) -> bytes:
    from vllm_omni.distributed.omni_connectors.utils.topology import same_topology

    provider = (sender["name"], sender["scope"])
    reply = await pool.collective_rpc(
        replica_id=0,
        method="authorize_ordered_stage_source",
        timeout=30.0,
        args=((index - 1, index, 0), provider, sender),
    )
    rows = _rows(reply, len(before))
    origin = rows[0].get("origin")
    for old, new in zip(before, rows, strict=True):
        if not (
            isinstance(origin, bytes)
            and origin
            and new.get("origin") == origin
            and same_topology(new.get("deployment"), dict(old["deployment"], authorized=True))
        ):
            raise RuntimeError(f"Conflicting native source binding for diffusion stage {index}")
    assert isinstance(origin, bytes)
    return origin


async def verify_diffusion_stages(pools: Sequence[Any], stages: Sequence[Any]) -> None:
    """Check every declared model edge, live endpoint and rank before admitting a request."""
    from vllm_omni.distributed.omni_connectors.utils.topology import diffusion_routes, request_graph
    from vllm_omni.worker.rust_full import NativeInputProcessor, _digest, _extension
    from vllm_omni.worker.rust_sender import check_sender_ranks, sender_settings

    if not stages or len(pools) != len(stages):
        raise ValueError("rust_full requires verified diffusion stage bindings before admission")
    native = _extension()
    if getattr(native, "STAGE_TRANSFER_API_VERSION", None) != 1:
        raise RuntimeError("Missing native diffusion stage transfer ABI")
    digest = _digest(native)
    request = request_graph(stages)
    edge = request[0] if request is not None else None
    routes = diffusion_routes(stages) if edge is None else [None, None]
    hooks = native.engine_edge_counts()
    senders: dict[int, dict[str, Any]] = {}
    cache_ranks: list[dict[str, Any]] = []
    workers: dict[int, list[dict[str, Any]]] = {}
    for index, (pool, stage, route) in enumerate(zip(pools, stages, routes, strict=True)):
        if (
            edge is not None
            and edge.image_priors
            and (stage.scheduler_config.max_num_seqs != 1 or stage.cache_config.enable_prefix_caching)
        ):
            raise ValueError("Native GLM requires max_num_seqs=1 and disabled prefix caching")
        if pool.stage_id != index or pool.stage_type != stage.stage_type or list(pool.live_replica_ids()) != [0]:
            raise ValueError(f"Expected one local replica for diffusion graph stage {index}")
        client = pool.stage_client
        hook = client.custom_process_input_func
        path = stage.custom_process_input_func
        # RequestEdge validates the pipeline's media requirements. Diffusion
        # never runs the LLM preprocessor, so its client gets the original
        # prompt directly and both metadata constructors set this flag false.
        multimodal = (
            False if edge is not None and stage.stage_type == "diffusion" else bool(stage.requires_multimodal_data)
        )
        if (
            client.model_stage != stage.model_stage
            or list(client.engine_input_source or ()) != list(stage.input_sources)
            or bool(getattr(client, "requires_multimodal_data", False)) != multimodal
            or getattr(client, "async_chunk_prewarm_payload_func", None) is not None
            or (hook is None) != (path is None)
            or (
                hook is not None
                and (
                    type(hook) is not NativeInputProcessor
                    or hook.path != path
                    or hook.engine_only is not (path in hooks)
                )
            )
        ):
            raise ValueError(f"Mismatched diffusion graph processor or source at stage {index}")
        reports = await pool.collective_rpc(replica_id=0, method="get_omni_connector_coverage", timeout=30.0)
        if pool.stage_type == "diffusion":
            workers[index] = _check_diffusion_worker(stage, reports, digest, native, edge)
        elif edge is not None:
            from vllm_omni.worker.rust_request import check_request_ranks

            cache_ranks = check_request_ranks(edge, pool.stage_vllm_config, reports)
        else:
            actual, width, runtime, providers = sender_settings(native, pool.stage_vllm_config)
            if (
                actual.stage != index
                or actual.model_stage != stage.model_stage
                or actual.processor != route.processor
                or width != stage.parallel_config.tensor_parallel_size
            ):
                raise ValueError("Worker sender does not match declared diffusion edge")
            senders[index] = check_sender_ranks(reports, width, actual, digest, runtime, providers)["worker_source"]

    bindings: dict[int, DiffusionBinding] = {}
    for index, rows in workers.items():
        local = rows[0]["deployment"]
        source = senders.get(index - 1)
        origin = None
        if source is not None:
            if not callable(getattr(native.StageTransfer, "_prepare_worker_frame", None)):
                raise RuntimeError("Missing native diffusion worker frame validation")
            if local["inputs"] != ["encoder_output"] or local["optional"]:
                raise ValueError("Worker conditioning input must be present and required")
            # Ordered NIXL peers verify the live contact and incarnation
            # during _seal. The direct NIXL digest is a different protocol.
            if local["provider"] != "NixlConnector" and local["inbound_identity"] != source.get("shared_sha256"):
                raise ValueError("Mismatched worker conditioning provider identity")
            origin = await _seal(pools[index], index, rows, source)
        elif any(row["deployment"]["authorized"] for row in rows):
            raise RuntimeError("Engine-only diffusion edge unexpectedly bound to a worker")
        elif local["inputs"]:
            peer = workers[index - 1][0]["deployment"]
            if (
                peer["target"] != index
                or peer["outputs"] != local["inputs"]
                or peer["scope"] != local["scope"]
                or peer["provider"] != local["provider"]
                or not local["inbound_identity"]
                or peer["outbound_identity"] != local["inbound_identity"]
                or workers[index - 1][0]["atomic"] != rows[0]["atomic"]
            ):
                raise ValueError(f"Conflicting diffusion providers or payload fields at stage {index}")
        identity, contact, store = None, None, None
        if edge is not None and edge.cache:
            from vllm_omni.distributed.omni_connectors.utils.ordered import STORES
            from vllm_omni.worker.rust_request import verify_request

            identity, contact = verify_request(
                edge, pools[index - 1], stages[index - 1], stages[index], cache_ranks, rows
            )
            if local["inbound_identity"] != identity:
                raise RuntimeError("Native KV identity disagrees with diffusion owner")
            if local["provider"] == "MooncakeTransferEngineConnector" or local["provider"] in STORES:
                from vllm_omni.worker.rust_request import authorize_cache_pairs

                store = await authorize_cache_pairs(pools[index - 1], pools[index], cache_ranks, rows)
        binding = DiffusionBinding(
            index,
            tuple(local["inputs"]),
            tuple(local["optional"]),
            tuple(local["outputs"]),
            origin,
            edge,
            identity,
            contact,
            store,
        )
        existing = getattr(pools[index], "_native_diffusion_binding", None)
        if existing is not None and binding != existing:
            raise RuntimeError("Cannot change a live native diffusion edge")
        bindings[index] = binding
    # No local admissions see an incomplete set of validated rank reports.
    for index, binding in bindings.items():
        pools[index]._native_diffusion_binding = binding
        if binding.cache_identity is not None:
            pools[index - 1]._native_request_cache = True

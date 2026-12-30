# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import ParallelConfig

logger = init_logger(__name__)


def _legacy_outstanding(plane: Any) -> dict[str, int]:
    """Observe the legacy owners between benchmark phases without draining them."""
    plane._raise_output_error()
    queue = plane._native_output_queue
    with queue.mutex:
        counts = {"batches": queue.unfinished_tasks}
    # A send may be waiting on I/O with the output lock held. Let the
    # off-clock polling loop retry without stalling the worker RPC thread.
    if not plane._native_output_lock.acquire(blocking=False):
        return {**counts, "busy": 1}
    try:
        counts["reserved"] = sum(plane._native_outputs_in_flight.values())
        counts["terminal"] = len(plane._native_terminal_pending)
        counts["deferred_releases"] = len(plane._deferred_shm_releases)
    finally:
        plane._native_output_lock.release()
    with plane._native_state_lock:
        counts["active"] = len(plane._native_requests)
    with plane._lock:
        counts["saves"] = sum(plane._pending_save_counts.values())
        counts["loads"] = len(plane._pending_load_reqs)
        counts["release_after_save"] = len(plane._release_after_save)
    return counts


class OmniWorkerMixin:
    """Shared Omni plugin and native KV connector setup for workers."""

    model_runner: Any
    parallel_config: ParallelConfig

    def get_omni_connector_runtime(self) -> tuple[int, str, str | None, bool | None] | None:
        """Report the active runner backend, never the requested environment."""
        from vllm_omni.distributed.omni_connectors.connectors.shm_connector import SharedMemoryConnector

        plane = getattr(self.model_runner, "_omni_data_plane", None)
        if plane is not None and getattr(plane, "backend", None) == "rust_full":
            return plane.report()
        connector = getattr(plane, "_omni_connector", None)
        if plane is None or connector is None:
            return None
        if connector is getattr(plane, "_rust_connector", None):
            return connector.report()
        if not isinstance(connector, SharedMemoryConnector) or connector._wire_mode not in (b"atomic-v1", b"locked-v2"):
            return None
        # Benchmarks probe the installed transport before timing. Detect a
        # missing native helper or a live Python save loop under the wrong arm.
        backend = plane._connector_backend
        if backend is None and plane._save_thread is not None and connector._batch_claim is None:
            name = "python"
        elif backend is not None and plane._save_thread is None and backend.connector is connector:
            if (backend.helper is None) != (connector._batch_claim is None):
                return None
            name = "python_batch" if backend.helper is None else "rust_helper"
        else:
            return None
        return (
            int(connector.stage_id),
            name,
            str(connector.config["wakeup_scope"]),
            connector._wire_mode == b"atomic-v1",
        )

    def authorize_native_cache_pair(self, peers: list[dict[str, Any]]) -> int:
        """Check the fixed callback for this rank before cache publication."""
        from vllm_omni.worker.rust_request import authorize_rank

        return authorize_rank(self.model_runner, peers)

    def authorize_omni_connector_peer(self, receipt: dict[str, Any]) -> bool:
        """Verify an upstream or callback address supplied during startup."""
        plane = getattr(self.model_runner, "_omni_data_plane", None)
        if plane is None or getattr(plane, "backend", None) != "rust_full" or plane._endpoint is None:
            raise RuntimeError("Missing native peer endpoint")
        plane._endpoint.authorize_peer(receipt)
        return True

    def get_omni_connector_coverage(self) -> dict[str, Any] | None:
        """Observe the active transport and outstanding work outside timed phases."""
        if getattr(self.model_runner, "_native_request_edge", None) is not None:
            from vllm_omni.worker.rust_request import request_coverage

            return request_coverage(self.model_runner)
        plane = getattr(self.model_runner, "_omni_data_plane", None)
        if plane is None:
            return None
        if getattr(plane, "backend", None) == "rust_full":
            return plane.coverage()
        runtime = self.get_omni_connector_runtime()
        if runtime is None:
            return None
        probe = getattr(self.model_runner, "_omni_connector_probe", None)
        outstanding = _legacy_outstanding(plane)
        report: dict[str, Any] = {
            "runtime": runtime,
            "outstanding": outstanding,
            "quiescent": not any(outstanding.values()),
            "tripwires": probe.snapshot() if probe is not None else {"enabled": False, "counts": {}},
        }
        if runtime[1] == "rust":
            import sys

            from vllm_omni.worker.rust_full import _digest

            native = sys.modules["_omni_shm"]
            connector = plane._rust_connector
            if not isinstance(connector._runtime, native.Runtime):
                raise RuntimeError("Unrecognized Rust connector extension")
            with connector._admission:
                report["transport"] = {
                    "accepted": connector._sequence,
                    "discarded_claims": connector._runtime.discarded_claims,
                }
            report["extension_sha256"] = _digest(native)
        return report

    def reset_weights(self) -> None:
        invalidate = getattr(self.model_runner.get_model(), "invalidate_weight_caches", None)
        if callable(invalidate):
            invalidate()
        super().reset_weights()  # type: ignore[misc]

    def prepare_first_frame_weight_change(self, has_active_requests: bool) -> bool:
        """Switch future requests to the downstream codec before either copy changes."""
        model = self.model_runner.get_model()
        decoder = getattr(model, "first_frame_decoder", None)
        if decoder is not None:
            # Each API frontend can only attest to its own outstanding requests.
            if self.parallel_config._api_process_count > 1:
                raise RuntimeError(
                    "Cannot change Talker or Code2Wav weights with multiple API frontends "
                    "while first-frame delivery is active"
                )
            if has_active_requests:
                raise RuntimeError("Drain active requests before changing first-frame decoder weights")
            self.model_runner.model_state.close_first_audio_sender()
            decoder.release()
            # An in-flight weight update can carry a kernel-format snapshot
            # taken before preflight retired this copy of the codec.
            model.retired_weight_names = {f"first_frame_decoder.{name}" for name, _ in decoder.named_parameters()}
            model.first_frame_decoder = None
            logger.warning(
                "Disabled Talker first-frame delivery for a weight change; the Code2Wav stage renders "
                "all audio until the stage restarts."
            )
        return True

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        from vllm_omni.plugins import load_omni_general_plugins

        load_omni_general_plugins()

    def compile_or_warm_up_model(self):
        runner = getattr(self, "model_runner", None)
        cache_warmup = (
            getattr(getattr(runner, "_native_request_edge", None), "cache", False)
            and getattr(runner, "kv_transfer_manager", None) is None
        )
        if cache_warmup and runner is not None:
            runner._native_cache_warmup = True
        try:
            result = super().compile_or_warm_up_model()  # type: ignore[misc]
        finally:
            if cache_warmup and runner is not None:
                runner._native_cache_warmup = False
        release = getattr(getattr(runner, "model", None), "release_idle_weights", None)
        if callable(release):
            release()
        return result

    def initialize_from_config(self, kv_cache_config) -> None:
        # The concrete GPU/NPU/XPU worker supplies this method through the MRO.
        super().initialize_from_config(kv_cache_config)  # type: ignore[misc]
        from vllm.distributed.kv_transfer import get_kv_transfer_group, has_kv_transfer_group

        if has_kv_transfer_group():
            from vllm_omni.diffusion.diffusion_kv.kv_connector import install_mooncake_cfg_fanout

            install_mooncake_cfg_fanout(get_kv_transfer_group())

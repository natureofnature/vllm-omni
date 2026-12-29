# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Opt-in, untimed checks for a dedicated native connector worker process."""

import importlib
import inspect
import sys
from functools import wraps
from typing import Any


class WorkerTripwires:
    """Install before the runner creates a plane, undo after both pumps stop."""

    def __init__(self, strict: bool, *, processor: str | None = None):
        from vllm_omni.distributed.omni_connectors.connectors.shm_connector import SharedMemoryConnector
        from vllm_omni.distributed.omni_connectors.utils.serialization import OmniSerde
        from vllm_omni.model_executor.stage_input_processors import qwen3_omni, qwen3_tts
        from vllm_omni.worker import omni_ar_model_runner
        from vllm_omni.worker.omni_data_plane import OmniRunnerDataPlane

        self._strict = strict
        self._counts: dict[str, int] = {}
        self._hooks: list[tuple[Any, str, Any, bool]] = []
        try:
            self._install(
                qwen3_omni,
                "python_builder",
                (
                    "thinker2talker_async_chunk",
                    "talker2code2wav_async_chunk",
                    "thinker2talker_full_payload",
                    "talker2code2wav_full_payload",
                ),
            )
            self._install(
                qwen3_tts,
                "python_builder",
                (
                    "talker2code2wav_async_chunk",
                    "talker2code2wav_async_chunk_batch",
                    "talker2code2wav_full_payload",
                    "talker2code2wav_token_only",
                ),
            )
            if processor and processor.startswith("vllm_omni.model_executor.stage_input_processors."):
                # Probe only the active model. Importing the entire registry
                # here would pull optional model dependencies into all workers.
                module, _, name = processor.rpartition(".")
                if module not in (qwen3_omni.__name__, qwen3_tts.__name__):
                    source = importlib.import_module(module)
                    batch = name + "_batch"
                    names = (name, batch) if hasattr(source, batch) else (name,)
                    self._install(source, "python_builder", names)
            self._install(OmniSerde, "python_codec", ("serialize", "serialize_into", "deserialize"))
            self._install(SharedMemoryConnector, "python_publish", ("_put",))
            self._install(SharedMemoryConnector, "python_receive", ("get",))
            self._install(
                OmniRunnerDataPlane,
                "python_accumulate",
                ("_consume_stage_payload", "_accumulate_payload", "_stage_full_payload_locked"),
            )
            self._install(OmniRunnerDataPlane, "python_io_loop", ("_save_loop", "_recv_loop"))
            self._install(
                omni_ar_model_runner,
                "python_snapshot",
                (
                    "pack_output_snapshot",
                    "snapshot_mm_payload",
                    "partition_flat_payload",
                ),
            )
            # Full outputs can bypass all three module helpers. Guard the
            # two runner branches corresponding to native.partition_output.
            self._install(
                omni_ar_model_runner.OmniARModelRunner,
                "python_snapshot",
                ("_build_pooler_output_from_cpu", "_build_async_chunk_outputs_from_mm"),
            )
        except BaseException:
            self.close()
            raise

    def _hook(self, function: Any, label: str):
        @wraps(function)
        def guarded(*args: Any, **kwargs: Any) -> Any:
            if label == "python_codec":
                caller = sys._getframe(1).f_globals.get("__name__", "")
                if not caller.startswith(("vllm_omni.worker.", "vllm_omni.distributed.omni_connectors.")):
                    return function(*args, **kwargs)
            self._counts[label] += 1
            if self._strict:
                raise RuntimeError(f"rust_full invoked {label} through {function.__qualname__}")
            return function(*args, **kwargs)

        return guarded

    def _install(self, owner: Any, label: str, names: tuple[str, ...]) -> None:
        self._counts.setdefault(label, 0)
        for name in names:
            original = inspect.getattr_static(owner, name)
            self._hooks.append((owner, name, original, name in vars(owner)))
            if isinstance(original, staticmethod):
                setattr(owner, name, staticmethod(self._hook(original.__func__, label)))
            else:
                setattr(owner, name, self._hook(original, label))

    def snapshot(self) -> dict[str, Any]:
        return {"enabled": True, "counts": self._counts.copy()}

    def close(self) -> None:
        while self._hooks:
            owner, name, original, direct = self._hooks.pop()
            if direct:
                setattr(owner, name, original)
            else:
                delattr(owner, name)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Reconstruct one Qwen3-Omni worker edge from trusted local CPU snapshots.

The capture contains host outputs *before* payload processing and serialized
packets from a separate Python run. The packets are validation oracles only.
"""

from __future__ import annotations

import hashlib
import json
import time
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

if __package__:
    from . import qwen3_campaign as campaign
else:
    import qwen3_campaign as campaign


def _canonical(value):
    """Keep tensor shape, dtype and bits. Ignore dictionary insertion order."""
    import torch

    if isinstance(value, torch.Tensor):
        raw = value.detach().contiguous().reshape(-1).view(torch.uint8).numpy()
        return ["tensor", str(value.dtype), list(value.shape), hashlib.sha256(raw).hexdigest()]
    if isinstance(value, dict):
        return ["dict", sorted((repr(k), _canonical(v)) for k, v in value.items())]
    if isinstance(value, (tuple, list)):
        return [_canonical(v) for v in value]
    if isinstance(value, bytes):
        return ["bytes", hashlib.sha256(value).hexdigest()]
    return value


def digest(value):
    return hashlib.sha256(json.dumps(_canonical(value), allow_nan=False).encode()).hexdigest()


@dataclass
class Replay:
    configs: list[dict]
    request: dict
    outputs: list[dict]
    packets: list[str]
    sizes: list[int]
    fixture_sha256: str
    registrations: int

    @property
    def streaming(self):
        return self.configs[0]["model"]["async_chunk"]


@dataclass
class _Trace:
    request: dict
    outputs: list[dict] = field(default_factory=list)
    packets: list[str] = field(default_factory=list)
    sizes: list[int] = field(default_factory=list)
    pending: int = 0
    terminal: bool = False

    def action(self, row):
        if row["event"] == "reserve_outputs":
            if self.terminal:
                raise ValueError("Reservation after terminal")
            self.pending += 1
        elif row["event"] == "output":
            self.pending -= 1
            if self.pending < 0 or len(row["inter_stage_outputs"]) != 1:
                raise ValueError("Unreserved or missing host output")
            self.outputs.append(row)
        else:
            if self.terminal:
                raise ValueError("Duplicate terminal")
            self.terminal = True

    def packet(self, row, codec):
        chunk = len(self.packets)
        data = row["encoded"]
        if (
            row["chunk"] != chunk
            or row["key_suffix"] != [str(row["stage"]), str(chunk)]
            or not row["ok"]
            or row["size"] != len(data)
            or row["sha256"] != hashlib.sha256(data).hexdigest()
        ):
            raise ValueError(f"Invalid captured wire packet {chunk}")
        self.packets.append(digest(codec.deserialize(data)))
        self.sizes.append(len(data))


def _read(folder, stage, codec):
    previous = -1
    paths = sorted(folder.glob(f"{stage}-*.msgpack"))
    if not paths or (folder / f"{stage}.error").exists():
        raise ValueError(f"Missing or failed capture for stage {stage}")
    for seq, path in enumerate(paths):
        raw = path.read_bytes()
        row = codec.deserialize(raw)
        if (
            path.name != f"{stage}-{seq:06d}.msgpack"
            or row["sequence"] != seq
            or row["stage"] != stage
            or row["time_ns"] < previous
            or (seq == 0) != (row["event"] == "config")
        ):
            raise ValueError(f"Invalid capture sequence at {path.name}")
        previous = row["time_ns"]
        yield row, hashlib.sha256(raw).hexdigest()


def load(folder: Path, stage: int):
    """Validate all reservations and wire packets before either endpoint starts."""
    from vllm_omni.distributed.omni_connectors.utils.serialization import OmniSerde

    codec = OmniSerde()
    configs, signatures = [], []
    streams, requests = {}, {}
    for row, sha in _read(folder, stage, codec):
        signatures.append(sha)
        event = row["event"]
        if event == "config":
            configs.append(row)
        elif event == "register":
            req = row["request"]
            key, stream = req["req_id"], req["external_req_id"]
            if key in requests or stream in streams or req.get("resumable"):
                raise ValueError("Replay requires distinct non-resumable requests")
            requests[key] = streams[stream] = _Trace(req)
        elif event == "wire":
            if row["stream"] not in streams:
                raise ValueError("Missing registration before packet")
            streams[row["stream"]].packet(row, codec)
        elif event in ("reserve_outputs", "output", "request_terminal"):
            if len(row["req_ids"]) != 1 or row["req_ids"][0] not in requests:
                raise ValueError("Expected a registered c1 request")
            requests[row["req_ids"][0]].action(row)
        elif event == "commit_resumable_outputs" and not row["commits"]:
            continue
        else:
            raise ValueError(f"Unexpected capture event {event}")
    if not requests or any(t.pending or not t.terminal or not t.outputs or not t.packets for t in requests.values()):
        raise ValueError("Incomplete c1 snapshot")
    # The receiving worker can run its own unrelated producer. Only its
    # immutable config matters to this edge.
    receiver, sha = next(_read(folder, stage + 1, codec))
    signatures.append(sha)
    configs.append(receiver)
    streaming = configs[0]["model"]["async_chunk"]
    for config in configs:
        if (
            config["model"]["async_chunk"] is not streaming
            or not config["static_weights"]
            or config["processor"] != campaign.processor(config["stage"], streaming)
        ):
            raise ValueError("Expected a fixed Qwen3-Omni edge with matching modes")
    if not streaming and any(len(t.packets) != 1 for t in requests.values()):
        raise ValueError("Full payload must produce one packet per request")
    # The GPU --smoke capture has a warmup before the c1 request. Route
    # late wire records by stream and retain only the final c1 workload.
    measured = next(reversed(requests.values()))
    return Replay(
        configs, measured.request, measured.outputs, measured.packets, measured.sizes, digest(signatures), len(requests)
    )


def _object(values):
    return SimpleNamespace(**{k: _object(v) if isinstance(v, dict) else v for k, v in values.items() if v is not None})


def config(case, side, replay):
    stage = case["stage"] + side
    if replay:
        recorded = replay.configs[side]
        model = _object(recorded["model"])
        extra = dict(recorded["extra"])
        dflash = recorded["uses_dflash"]
    else:
        model = SimpleNamespace(
            model_stage=("thinker", "talker")[stage],
            async_chunk=True,
            supports_resumable_speech=True,
            supports_pending_generation=False,
            hf_config=SimpleNamespace(
                im_start_token_id=151644,
                user_token_id=872,
                talker_config=SimpleNamespace(accept_hidden_layer=24),
                thinker_config=SimpleNamespace(audio_token_id=151675, image_token_id=151655, video_token_id=151656),
            ),
        )
        extra = {}
        dflash = False
    model.stage_id = stage
    model.use_v2_model_runner = True
    model.supports_native_mrv2_data_plane = True
    model.worker_type = "ar" if stage < 2 else "generation"
    model.custom_process_next_stage_input_func = campaign.processor(stage, model.async_chunk)
    extra.update(
        stage_id=stage,
        implementation="rust" if case["arm"] == "E" else "python",
        role="receiver" if stage else "sender",
        wakeup_scope=case["scope"],
        atomic_chunk_shm=case["mode"] == "atomic",
    )
    model.stage_connector_config = {"name": "SharedMemoryConnector", "extra": extra}
    return SimpleNamespace(
        model_config=model,
        scheduler_config=SimpleNamespace(max_num_seqs=case["width"]),
        parallel_config=SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=1),
        speculative_config=SimpleNamespace(method="dflash") if dflash else None,
        lora_config=None,
        weight_transfer_config=None,
    )


def request(lane, replay):
    if replay:
        values = dict(replay.request)
        entries = values.pop("additional_information")
        req = _object(values)
        req.additional_information = (
            SimpleNamespace(entries={key: _object(v) for key, v in entries.items()}) if entries else None
        )
    else:
        req = SimpleNamespace(
            prompt_token_ids=[151644, 872, 151675],
            sampling_params=SimpleNamespace(stop_token_ids=[151645], _all_stop_token_ids={151645}, min_tokens=0),
            additional_information=None,
        )
    req.request_id = req.req_id = f"i{lane}"
    req.external_req_id = f"e{lane}"
    return req


def output(requests, row):
    from vllm_omni.outputs import OmniModelRunnerOutput

    def keyed(name, convert):
        values = row.get(name)
        if values is None:
            return None
        if not values:
            return {}
        value = values[row["req_ids"][0]]
        return {req.req_id: convert(value) for req in requests}

    values = row["inter_stage_outputs"]
    samples = row["sampled_token_ids"]
    item = OmniModelRunnerOutput(
        req_ids=[req.req_id for req in requests],
        sampled_token_ids=samples * len(requests) if samples is not None else None,
        sampled_token_ids_materialized=row["sampled_token_ids_materialized"],
        prompt_logprobs_dict={},
        pooler_output=values,
        inter_stage_outputs=values,
        full_payload_token_ranges=keyed("full_payload_token_ranges", tuple),
        full_payload_prefix_cache_keys=keyed("full_payload_prefix_cache_keys", frozenset),
    )
    if row.get("perf_chunks"):
        item._duplex_perf_chunks = keyed("perf_chunks", tuple)
    return item


def publish(plane, native, item, req_ids):
    if item is None:
        plane.request_terminal(set(req_ids))
    else:
        # The timed path starts with a materialized output. Pair each
        # reservation with its host result and terminalize after the last.
        if native:
            plane.reserve_output(item)
        else:
            item._native_output_admissions = plane.reserve_outputs(item.req_ids)
        plane.publish_output(item)


def settle(plane):
    plane.drain_outputs()
    state = plane.get_omni_connector_output()
    if state.permanent_send_failures or state.permanent_recv_failures:
        raise RuntimeError(f"Transfer failure: {state}")


def qualify(factory, case, replay):
    """Determine the emitting steps with a separate, untimed real SHM peer."""
    import _omni_shm

    from vllm_omni.distributed.omni_connectors.utils.serialization import OmniSerde

    codec = OmniSerde()
    req = request(0, replay)
    stage = case["stage"]
    got, sizes, steps = [], [], []
    peer = _omni_shm.ShmBackend(case["scope"], stage + 1, case["mode"] == "atomic")
    with closing(peer), closing(factory(case, 0, replay)) as plane:
        plane.register_request(req)
        outputs = [output([req], row) for row in replay.outputs]
        for index, item in enumerate([*outputs, None]):
            publish(plane, case["arm"] == "E", item, [req.req_id])
            settle(plane)
            # A committed locked-v2 packet can remain under its writer's
            # advisory lock during post-commit accounting. A first miss is
            # inconclusive when the sender has already advanced its index.
            if item is None:
                expected = len(replay.packets)
            elif case["arm"] == "E":
                expected = plane.coverage()["endpoint"]["sent"]
            else:
                expected = plane._put_req_chunk.get(req.external_req_id, 0)
            deadline = time.monotonic() + 5
            while True:
                status, data, reason = peer.claim(f"{req.external_req_id}_{stage}_{len(got)}")
                if status == "miss":
                    if len(got) < expected:
                        if time.monotonic() >= deadline:
                            raise TimeoutError(f"Missing published packet {len(got)} at step {index}")
                        time.sleep(0.0001)
                        continue
                    break
                if status != "claimed":
                    raise RuntimeError(f"Claim failed: {reason}")
                if steps and steps[-1] == index:
                    raise ValueError("Multiple packets per host output require a different scheduler contract")
                got.append(digest(codec.deserialize(data)))
                sizes.append(len(data))
                steps.append(index)
        native = None
        if case["arm"] == "E":
            producer = plane.coverage()["producer"]
            native = {name: producer[name] for name in ("built", "deferred_frames")}
    if got != replay.packets:
        raise RuntimeError(f"Packet mismatch for {case['arm']} on edge {stage} ({len(got)} vs {len(replay.packets)})")
    return dict(steps=steps, packet_sha256=got, packet_sizes=sizes, captured_sizes=replay.sizes, native=native)

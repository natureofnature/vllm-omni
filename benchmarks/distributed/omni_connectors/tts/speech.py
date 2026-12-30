# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Run a pinned Qwen3-TTS CustomVoice workload on one CUDA device.

See the campaign guide for launch order and controls. Each invocation writes a
new results.jsonl, a scoped deployment file, and sample waveforms for replay.
"""

import argparse
import asyncio
import hashlib
import importlib.metadata
import json
import os
import platform
import sys
import uuid
from pathlib import Path
from time import perf_counter as now

import yaml
from attest import verify_coverage

TEXTS = [
    ("English", "Ryan", "The first train leaves at seven. Meet me near the clock in the main hall."),
    ("Chinese", "Vivian", "请把窗边那本蓝色的书放回架子上，明天早上我再来看。"),
    ("English", "Ryan", "In the garden, three sparrows are taking turns at the water bowl."),
    ("Chinese", "Vivian", "当窗外的雨停下来，街边的小店也陆续打开了门。"),
    ("English", "Ryan", "Take the next left and walk past the library to reach the playground."),
    ("Chinese", "Vivian", "本周末新开的展览会介绍古代人怎样航海和辨认方向。"),
    ("English", "Ryan", "The package arrived on Tuesday, two days earlier than expected."),
    ("Chinese", "Vivian", "今天下午四点开会，一起讨论下一次测试的安排。"),
]


def sha(content):
    return hashlib.sha256(content).hexdigest()


def digest(path):
    return sha(Path(path).read_bytes())


def prompts(model):
    from transformers import AutoTokenizer
    from vllm_omni.model_executor.models.qwen3_tts.configuration_qwen3_tts import Qwen3TTSConfig
    from vllm_omni.model_executor.models.qwen3_tts.prompt_embeds_builder import Qwen3TTSPromptEmbedsBuilder

    tokenizer = AutoTokenizer.from_pretrained(
        model, trust_remote_code=False, padding_side="left", local_files_only=True
    )
    config = Qwen3TTSConfig.from_pretrained(model, local_files_only=True).talker_config
    result = []
    for lang, speaker, text in TEXTS:
        args = dict(task_type=["CustomVoice"], speaker=[speaker], language=[lang], text=[text], max_new_tokens=[256])
        n = Qwen3TTSPromptEmbedsBuilder.estimate_prompt_len_from_additional_information(
            additional_information=args,
            task_type="CustomVoice",
            tokenize_prompt=lambda t: tokenizer(t, padding=False)["input_ids"],
            codec_language_id=config.codec_language_id,
            spk_is_dialect=getattr(config, "spk_is_dialect", None),
            estimate_ref_code_len=lambda x: None,
        )
        if not (0 < n < 512):
            raise ValueError("Prompt length is outside the benchmark range")
        result.append(dict(prompt_token_ids=[0] * n, additional_information=args))
    return result


def config(root, out, scope, full):
    cfg = yaml.safe_load((root / "vllm_omni/deploy/qwen3_tts.yaml").read_text())
    cfg["async_chunk"] = not full
    if not (len(cfg["stages"]) == 2 and all(x.get("enable_prefix_caching") is False for x in cfg["stages"])):
        raise ValueError("Expected two stages with prefix caching disabled")
    extra = cfg["connectors"]["connector_of_shared_memory"]["extra"]
    extra.update(atomic_chunk_shm=True, wakeup_scope=scope)
    for stage in cfg["stages"]:
        stage.update(max_num_seqs=8, devices="0", enforce_eager=True)
        samp = stage["default_sampling_params"]
        samp.update(seed=42)
        if not stage["stage_id"]:
            samp.update(min_tokens=64, max_tokens=64)
    path = out / "deploy.yaml"
    path.write_text(yaml.safe_dump(cfg))
    extra["wakeup_scope"] = "<launch>"
    return str(path.resolve()), sha(yaml.safe_dump(cfg, sort_keys=True).encode())


def sample_process_tree():
    """Capture the client and its active descendants outside the request clock."""
    import psutil

    root = psutil.Process()
    samples = {}
    try:
        for proc in (root, *root.children(recursive=True)):
            with proc.oneshot():
                key = proc.pid, proc.create_time()
                cpu = proc.cpu_times()
                # Reaped-child counters only flag churn. Adding them again
                # would double-count descendants already sampled directly.
                samples[key] = (
                    cpu.user + cpu.system,
                    cpu.children_user + cpu.children_system,
                    proc.memory_info().rss,
                )
    except psutil.Error:
        return None
    return samples


def process_cost(before, after, salt):
    """Drop CPU deltas on PID churn. RSS is a sum at the endpoints only."""

    def digest_keys(sample):
        if not sample:
            return None
        return sha(salt + repr(sorted(sample)).encode())

    def rss(sample):
        return sum(v[2] for v in sample.values()) if sample else None

    reason = None
    if not before or not after:
        reason = "snapshot_unavailable"
    elif before.keys() != after.keys():
        reason = "process_set_changed"
    elif any(before[k][1] != after[k][1] for k in before):
        reason = "child_exited"
    elif any(before[k][0] > after[k][0] for k in before):
        reason = "clock_regressed"
    return {
        "invalid": reason,
        "process_counts": [len(before or {}), len(after or {})],
        "process_digests": [digest_keys(before), digest_keys(after)],
        "cpu_seconds": None if reason else sum(after[k][0] - before[k][0] for k in before),
        "rss_bytes": [rss(before), rss(after)],
    }


async def launch(args):
    from copy import deepcopy

    import _omni_shm
    import numpy as np
    import soundfile as sf
    import torch
    import vllm_omni
    from vllm.sampling_params import RequestOutputKind
    from vllm_omni.entrypoints.async_omni import AsyncOmni
    from vllm_omni.worker.sampling_utils import apply_fixed_seed_to_sampling_params, get_tts_local_seed

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any((out / name).exists() for name in ("results.jsonl", "deploy.yaml")):
        raise FileExistsError("Choose a new directory for this run")
    salt = os.urandom(16)
    root = Path(vllm_omni.__file__).resolve().parents[1]
    ext = Path(_omni_shm.__file__).resolve()
    if not (ext.parent == root and ext.name == "_omni_shm.so"):
        raise ValueError("The extension must come from the measured source tree")
    scope = uuid.uuid4().hex
    file, fingerprint = config(root, out, scope, args.full)
    pack = prompts(args.model)
    revision = (root / "REV").read_text().strip()
    if args.dry:
        print("dry", revision, [len(p["prompt_token_ids"]) for p in pack], fingerprint)
        return
    if not (torch.cuda.is_available() and torch.accelerator.device_count() == 1):
        raise ValueError("Allocate exactly one CUDA device")
    with (out / "results.jsonl").open("x") as record:

        def log(kind, **data):
            print(
                json.dumps(dict(kind=kind, time=now(), **data), sort_keys=True, default=str, allow_nan=False),
                file=record,
                flush=True,
            )

        log(
            "start",
            args=vars(args),
            scope=scope,
            backend=args.arm,
            revision=revision,
            tree=(root / "TREE").read_text().strip(),
            model=Path(args.model).name,
            model_config=digest(Path(args.model) / "config.json"),
            prompt_sha256=sha(json.dumps(pack, sort_keys=True).encode()),
            deploy=fingerprint,
            extension=digest(ext),
            script=digest(__file__),
            visible=os.environ["CUDA_VISIBLE_DEVICES"],
            gpu=torch.cuda.get_device_name(),
            gpu_uuid=str(torch.cuda.get_device_properties(0).uuid),
            cpus=sorted(os.sched_getaffinity(0)),
            host=sha(platform.node().encode() + Path("/proc/sys/kernel/random/boot_id").read_bytes()),
            versions={n: importlib.metadata.version(n) for n in ("vllm", "torch", "transformers")},
        )
        engine = AsyncOmni(model=args.model, deploy_config=file, stage_init_timeout=750)

        async def rpc(name):
            rows = await engine.collective_rpc(name, timeout=30, stage_ids=[0, 1])
            if not (len(rows) == 2 and all(len(a) == 1 and a[0] for a in rows)):
                raise ValueError("Missing or duplicate stage report")
            return [a[0] for a in rows]

        async def check(phase, prev=None, requests=0):
            deadline = now() + 20
            while True:
                reports = await rpc("get_omni_connector_coverage")
                if all(r["quiescent"] for r in reports):
                    break
                if now() > deadline:
                    raise RuntimeError("worker cleanup did not settle", reports)
                await asyncio.sleep(0.03)
            log("coverage", phase=phase, reports=reports)
            verify_coverage(
                reports,
                prev,
                dict(backend=args.arm, scope=scope, args=vars(args), extension=digest(ext)),
                args.proof,
                requests,
            )
            return reports

        async def ask(index, phase, start):
            prompt = deepcopy(pack[index % len(pack)])
            rid = f"{scope}-{phase}-{index}"
            events = []
            finishes = 0
            settings = deepcopy(params)
            for stage, param in enumerate(settings):
                apply_fixed_seed_to_sampling_params(param, 42 + index, seed_talker_mtp=stage == 0)
            if not (get_tts_local_seed(settings[0]) == settings[0].seed == 42 + index):
                raise ValueError("Unexpected per-request seed")
            if not (settings[0].min_tokens == settings[0].max_tokens == 64):
                raise ValueError("Expected exactly 64 generation tokens")
            prompt["additional_information"]["max_new_tokens"] = [64]
            async for msg in engine.generate(
                prompt, request_id=rid, output_modalities=["audio"], sampling_params_list=settings
            ):
                at = now() - start
                if msg.finished:
                    finishes += 1
                mm = msg.outputs[0].multimodal_output or {}
                val = mm.get("audio")
                if val is None:
                    continue
                pieces = [
                    x.flatten() for x in (val if isinstance(val, list) else [val]) if torch.is_tensor(x) and x.numel()
                ]
                if pieces:
                    events.append((at, msg.finished, pieces, mm.get("sr")))
            return start, now() - start, index, finishes, events

        async def phase(label, count, limit):
            sem = asyncio.Semaphore(limit)
            active = peak = 0

            async def offered(i):
                nonlocal active, peak
                async with sem:
                    active += 1
                    peak = max(active, peak)
                    try:
                        return await asyncio.wait_for(ask(i, label, now()), timeout=300)
                    finally:
                        active -= 1

            tree_before = sample_process_tree()
            origin = now()
            answers = await asyncio.gather(*[offered(i) for i in range(count)])
            wall = now() - origin
            tree_after = sample_process_tree()
            if not (peak == min(limit, count)):
                raise ValueError("Target concurrency was not reached")
            durations = []
            for start, end, i, fin, events in answers:
                if not (events and fin == 1):
                    raise ValueError("Missing audio or duplicate finish")
                rates = set()
                for _, _, _, rate in events:
                    if rate is not None:
                        rates.update(int(r) for r in (rate if isinstance(rate, list) else [rate]))
                if not (len(rates) == 1 and min(rates) > 0):
                    raise ValueError("Invalid or inconsistent sample rate")
                sr = rates.pop()
                chunks = [torch.cat(xs).detach().float().cpu().numpy() for _, _, xs, _ in events]
                if len(chunks) > 1 and events[-1][1]:
                    prior = np.concatenate(chunks[:-1])
                    if len(chunks[-1]) >= len(prior) and np.array_equal(chunks[-1][: len(prior)], prior):
                        raise ValueError("Final delta repeats a full prefix; inspect output kind")
                a = np.concatenate(chunks)
                if not (len(a) > 0 and np.isfinite(a).all() and (np.max(np.abs(a)) > 1e-05)):
                    raise ValueError("Nonfinite, silent or missing output")
                expected = [120960] if args.full else [1920, 48000, 48000, 24960]
                if not (sr == 24000 and [len(c) for c in chunks] == expected):
                    raise ValueError("Unexpected waveform lengths")
                d = len(a) / sr
                durations.append(d)
                log(
                    "request",
                    phase=label,
                    index=i,
                    prompt=i % len(pack),
                    seed=42 + i,
                    start=start,
                    ttfa=events[0][0],
                    end=end,
                    finishes=fin,
                    sr=sr,
                    samples=len(a),
                    duration=d,
                    rtf=end / d,
                    arrivals=[e[0] for e in events],
                    lengths=[len(c) for c in chunks],
                    hash=sha(a.tobytes()),
                    rms=float(np.sqrt(np.mean(np.square(a)))),
                )
                if label == "c1" and i < 2:
                    sf.write(out / f"sample-{i}.wav", a, sr, subtype="FLOAT")
            log(
                "summary",
                phase=label,
                count=count,
                limit=limit,
                peak=peak,
                origin=origin,
                wall=wall,
                service=process_cost(tree_before, tree_after, salt),
                seconds=sum(durations),
                throughput=sum(durations) / wall,
            )

        try:
            runtime = await rpc("get_omni_connector_runtime")
            params = engine.resolve_sampling_params_list(None, allow_delta_coercion=True)
            if not (
                len(params) == 2 and all(p.seed == 42 and p.output_kind == RequestOutputKind.DELTA for p in params)
            ):
                raise ValueError("Expected seeded DELTA sampling on two stages")
            if not (params[0].min_tokens == params[0].max_tokens == 64 and params[0].temperature > 0):
                raise ValueError("The fixed workload requires 64 sampled tokens")
            log(
                "verified",
                reports=runtime,
                sampling=[
                    {
                        k: getattr(s, k)
                        for k in ("temperature", "min_tokens", "max_tokens", "seed", "top_k", "output_kind")
                    }
                    for s in params
                ],
            )
            prev = await check("startup")
            for label, count, limit in [("warm1", 1, 1), ("warm8", 8, 8), ("c1", 8, 1), ("c8", 32, 8)]:
                if args.smoke:
                    count = min(count, 1 if label == "warm1" else (2 if limit == 1 else 8))
                await phase(label, count, limit)
                prev = await check(label, prev, count)
        finally:
            engine.shutdown()
        log("complete")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sampling", choices=["fixed"], default="fixed")
    p.add_argument("--arm", required=True, choices=["python", "rust", "rust_full"])
    p.add_argument("--model", required=True)
    p.add_argument("--full", action="store_true")
    p.add_argument("--proof", action="store_true")
    p.add_argument("--dry", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    os.environ["VLLM_OMNI_CONNECTOR_BACKEND"] = args.arm
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    if os.environ.get("OMNI_TTS_AUDIT") or sys.flags.optimize:
        raise ValueError("Disable external tracing and run with Python assertions enabled")
    if args.proof:
        os.environ["VLLM_OMNI_CONNECTOR_TRIPWIRES"] = "1"
    else:
        os.environ.pop("VLLM_OMNI_CONNECTOR_TRIPWIRES", None)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    asyncio.run(launch(args))

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Measure one Qwen3-Omni connector arm per fresh two-GPU process."""

import argparse
import asyncio
import hashlib
import importlib.metadata
import json
import math
import multiprocessing as mp
import os
import platform
import random
import subprocess
import sys
import time
import uuid
from functools import lru_cache
from pathlib import Path

import numpy as np
import psutil
import soundfile as sf
import yaml

if __package__:
    from . import qwen3_campaign as campaign
else:
    import qwen3_campaign as campaign

QUESTION = (
    "Please say exactly this sentence out loud: The little fox crossed the bridge to meet a friend, "
    "and they spent the afternoon walking through a sunny garden."
)
now = time.monotonic


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="Qwen/Qwen3-Omni-30B-A3B-Instruct")
    p.add_argument("--campaign", choices=["legacy", "full"], default="legacy")
    p.add_argument("--backend", choices=["python", "python_batch", "rust_helper", "rust", "rust_full"], required=True)
    p.add_argument("--tripwires", action="store_true", help="Untimed A/E fallback probe, excluded from timing")
    p.add_argument("--deploy-config", type=Path, help="Base Qwen3-Omni configuration before benchmark overrides")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--mode", choices=["atomic", "locked"], default="atomic")
    p.add_argument("--full-payload", action="store_true")
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--c1", type=int)
    p.add_argument("--c8", type=int)
    p.add_argument("--rate", type=float, help="Legacy open-loop offered requests/s at concurrency 8")
    p.add_argument("--inject-ms", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--request-timeout", type=float, default=240)
    p.add_argument("--label", choices=["main", "A0", "AA", "injected"], default="main")
    p.add_argument("--position", type=int, choices=range(1, 5))
    p.add_argument("--block", type=int)
    p.add_argument("--release", action="store_true", help="Require provenance and block metadata")
    p.add_argument("--smoke", action="store_true", help="One warm-up and one measured request")
    for name in ("revision", "tree", "vllm-revision", "model-revision"):
        p.add_argument("--" + name, help="Identifier for archival runs")
    args = p.parse_args()
    full = args.campaign == "full"
    if (full and args.backend not in campaign.ARMS) or (not full and args.backend == "rust_full"):
        p.error("Select python, rust or rust_full for the full campaign; rust_full requires --campaign full")
    if full and (args.rate is not None or args.label == "A0"):
        p.error("Full campaigns use a verified closed loop; omit --rate and --label A0")
    if args.c1 is None:
        args.c1 = 36 if full else 20
    if args.c8 is None:
        args.c8 = 24 if full else 32
    if args.rate is None and not full:
        args.rate = 2.0
    if args.tripwires:
        if not full or args.backend not in ("python", "rust_full") or args.release or args.label != "main":
            p.error("Use --tripwires only for separate A/E probes without --release or a control label")
        args.label = "proof"
    if full and args.label in ("AA", "injected") and args.backend != "python":
        p.error("Full campaign controls must use --backend python")
    if full and args.full_payload and (args.release or args.label == "injected"):
        p.error("Full-payload delivery has no streaming primary metric; collect descriptive runs without --release")
    if full and args.release:
        if args.smoke or args.c1 != 36 or args.c8 < 24:
            p.error("Full campaign measurements require --c1 36 and --c8 >=24")
        if args.label == "main" and (args.block not in range(1, 7) or args.position not in range(1, 4)):
            p.error("Full campaign main launches require --block 1..6 and --position 1..3")
    if args.label == "A0" and (args.backend != "python" or args.release):
        p.error("A0 is an unverified Python diagnostic only")
    if args.release and (
        ((not full or args.label == "main") and (args.block is None or args.position is None))
        or not args.vllm_revision
        or any(
            not value or len(value) != 40 or any(c not in "0123456789abcdef" for c in value)
            for value in (args.revision, args.tree, args.model_revision)
        )
    ):
        p.error("Require --block, --position, --vllm-revision and full commit/tree/model IDs")
    if (args.inject_ms > 0) != (args.label == "injected"):
        p.error("Use --label injected with a positive --inject-ms")
    if args.smoke:
        args.warmup, args.c1, args.c8 = 1, 1, 0
    if (
        not all(math.isfinite(v) for v in (args.inject_ms, args.request_timeout))
        or min(args.c1, args.c8, args.inject_ms) < 0
        or min(args.warmup, args.request_timeout) <= 0
        or (args.rate is not None and (not math.isfinite(args.rate) or args.rate <= 0))
        or not (args.c1 or args.c8)
    ):
        p.error("Require warm-up, positive rate and timeout, and at least one measured request")
    return args


def deployment(args, scope):
    import vllm_omni

    base = args.deploy_config or Path(vllm_omni.__file__).parent / "deploy/qwen3_omni_moe.yaml"
    cfg = yaml.safe_load(base.read_text())
    cuda = cfg["platforms"]["cuda"]
    cuda["cuda_mps"] = False
    cfg["async_chunk"] = not args.full_payload
    for section in (cfg, cuda):
        section["connectors"]["connector_of_shared_memory"]["extra"].update(
            atomic_chunk_shm=args.mode == "atomic", wakeup_scope=scope
        )
    for stage in cfg["stages"]:
        i = stage["stage_id"]
        stage["default_sampling_params"]["seed"] = args.seed
        stage.update(
            devices="0" if i == 0 else "1",
            enforce_eager=True,
            max_num_seqs=8,
            gpu_memory_utilization=[0.80, 0.50, 0.18][i],
            max_model_len=4096,
        )
    path = args.output_dir / "deploy.yaml"
    path.write_text(yaml.safe_dump(cfg))
    # Keep the random per-launch namespace out of comparisons.
    for section in (cfg, cuda):
        section["connectors"]["connector_of_shared_memory"]["extra"]["wakeup_scope"] = "<launch>"
    fingerprint = hashlib.sha256(yaml.safe_dump(cfg, sort_keys=True).encode()).hexdigest()
    return str(path.resolve()), fingerprint


def verify_sources(args, root, version):
    if args.vllm_revision and args.vllm_revision.removeprefix("v") != version.split("+")[0]:
        raise ValueError(f"Installed vLLM {version} differs from {args.vllm_revision}")
    model = Path(args.model)
    if model.is_dir() and args.model_revision:
        resolved = model.resolve()
        if resolved.parent.name != "snapshots" or resolved.name != args.model_revision:
            raise ValueError("Use the pinned local model snapshots/<revision> directory")
    if not (args.revision or args.tree):
        return None
    if (root / ".git").exists():
        git = ["git", "-C", str(root)]
        revision, tree = subprocess.check_output([*git, "rev-parse", "HEAD", "HEAD^{tree}"], text=True).splitlines()
        paths = ["vllm_omni", "rust"]
        if args.campaign == "full":
            paths.append("benchmarks/distributed/omni_connectors")
        subprocess.run([*git, "diff", "--quiet", "HEAD", "--", *paths], check=True)
        origin = "checkout"
    else:
        revision, tree = ((root / name).read_text().strip() for name in ("REV", "TREE"))
        origin = "archive"
    if (revision, tree) != (args.revision, args.tree):
        raise ValueError(f"Expected --revision {revision} --tree {tree} for the loaded package")
    return origin


def metadata(args, scope, deployment_sha256):
    import vllm_omni

    versions = {name: importlib.metadata.version(name) for name in ("vllm", "torch", "transformers")}
    root = Path(vllm_omni.__file__).resolve().parents[1]
    source = verify_sources(args, root, versions["vllm"])
    ext = None
    if args.backend in ("rust", "rust_helper", "rust_full"):
        import _omni_shm

        ext = hashlib.sha256(Path(_omni_shm.__file__).read_bytes()).hexdigest()
    cards = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version", "--format=csv,noheader"], text=True
    )
    return dict(
        args=vars(args),
        driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        scope=scope,
        kernel=platform.release(),
        python=platform.python_version(),
        cpus=sorted(os.sched_getaffinity(0)),
        cards=cards.splitlines(),
        visible=os.getenv("CUDA_VISIBLE_DEVICES"),
        versions=versions,
        source=source,
        deployment_sha256=deployment_sha256,
        extension_sha256=ext,
        question=QUESTION,
        **(campaign.provenance(root, ext, controller=True) if args.campaign == "full" else {}),
    )


def sample_memory(pipe, pids, path, prefix):
    """Run outside the timing client's interpreter and serving process tree snapshot."""
    processes = [psutil.Process(pid) for pid in pids]
    samples = rss = unread = 0
    while True:
        rss = max(rss, sum(p.memory_info().rss for p in processes))
        size = 0
        with os.scandir(path) as files:
            for f in files:
                if f.name.startswith(prefix) and len(f.name) == len(prefix) + 64:
                    try:
                        size += f.stat().st_size
                    except FileNotFoundError:
                        pass
        unread = max(unread, size)
        samples += 1
        if samples == 1:
            pipe.send("ready")
        if pipe.poll(0.05):
            pipe.recv()
            pipe.send(dict(samples=samples, sampled_peak_rss=rss, sampled_peak_unread=unread))
            return


class Meter:
    def __init__(self, scope, mode):
        root = psutil.Process()
        self.processes = [root, *root.children(recursive=True)]
        suffix = f"{os.getuid()}_{hashlib.sha256(scope.encode()).hexdigest()[:24]}"
        visible = Path(f"/dev/shm/omni_shm_visible_{suffix}")
        stages = {name.split("_")[0] for name in os.listdir(visible)}
        if not {"0", "1", "2"} <= stages:
            raise RuntimeError(f"Missing SHM endpoint in benchmark scope, observed {stages}")
        path = Path(str(visible) + "_locked_chunks") if mode == "atomic" else Path("/dev/shm")
        prefix = "" if mode == "atomic" else f"omni_shm_v1_{suffix}_"
        context = mp.get_context("spawn")
        self.pipe, child = context.Pipe()
        self.sampler = context.Process(
            target=sample_memory, args=(child, [p.pid for p in self.processes], path, prefix), daemon=True
        )
        self.sampler.start()
        child.close()
        try:
            if not self.pipe.poll(30) or self.pipe.recv() != "ready":
                raise TimeoutError("No first memory sample")
        except (EOFError, TimeoutError) as exc:
            self.pipe.close()
            self.sampler.terminate()
            self.sampler.join()
            raise RuntimeError("Sampler failed to start") from exc

    def cpu(self):
        result = {}
        for p in self.processes:
            c = p.cpu_times()
            result[p.pid] = c.user + c.system
        return result

    def pss(self):
        return sum(p.memory_full_info().pss for p in self.processes)

    def finish(self):
        try:
            self.pipe.send("stop")
            if not self.pipe.poll(10):
                raise TimeoutError("No sampler result")
            return self.pipe.recv()
        finally:
            self.pipe.close()
            self.sampler.join(5)
            if self.sampler.is_alive():
                self.sampler.terminate()
                self.sampler.join()


async def verify(engine, args, scope, log):
    from vllm.sampling_params import RequestOutputKind

    reports = None
    if args.label != "A0":
        reports = await engine.collective_rpc("get_omni_connector_runtime", timeout=30, stage_ids=[0, 1, 2])
        expected = [(i, args.backend, scope, args.mode == "atomic") for i in range(3)]
        if len(reports) != 3 or any(len(r) != 1 or not r[0] or tuple(r[0]) != e for r, e in zip(reports, expected)):
            raise RuntimeError(f"Unexpected SHM worker reports: {reports}")
    params = engine.resolve_sampling_params_list(None, allow_delta_coercion=True)
    if len(params) != 3 or any(p.seed != args.seed or p.output_kind != RequestOutputKind.DELTA for p in params):
        raise RuntimeError(f"Expected three seeded DELTA stages, got {params}")
    fields = (
        "seed",
        "temperature",
        "top_k",
        "top_p",
        "min_p",
        "max_tokens",
        "min_tokens",
        "repetition_penalty",
        "frequency_penalty",
        "presence_penalty",
        "n",
        "stop_token_ids",
        "output_kind",
    )
    verified = dict(reports=reports, sampling=[{k: getattr(p, k, None) for k in fields} for p in params])
    if campaign.need_coverage(vars(args)):
        verified["controller_plan"] = [
            dict(
                stage=stage.stage_id,
                model_stage=stage.model_stage,
                sources=stage.input_sources,
                async_chunk=stage.connector_config.async_chunk,
                input=stage.custom_process_input_func,
                builder=stage.custom_process_next_stage_input_func,
                expand=stage.prompt_expand_func,
                prewarm=stage.async_chunk_prewarm_payload_func,
            )
            for stage in engine.stage_configs
        ]
        campaign.check_controller_plan(verified, not args.full_payload)
    log("verified", **verified)


def sample_rate(value):
    values = value if isinstance(value, list) else [value]
    rates = {int(v) for v in values}
    if len(rates) != 1:
        raise ValueError(f"Expected one audio sample rate, received {rates}")
    return rates.pop()


def p99(data):
    return float(np.percentile(data, 99)) if data else None


@lru_cache(maxsize=1)
def _controller_hash(file):
    return campaign.sha(Path(file))


def controller_snapshot():
    """Read this process after worker quiescence. Never import a control's extension."""
    native = sys.modules.get("_omni_shm")
    record = dict(pid=os.getpid(), loaded=native is not None)
    if native is None:
        return record
    if getattr(native, "CONTROLLER_COUNTER_ABI", None) != 2:
        raise ValueError("controller counter ABI 2 required")
    named = native.input_policy_counts()
    token = named[campaign.TOKEN_INPUT]
    outcomes = native.worker_input_counts(campaign.processor(0, False), campaign.TOKEN_INPUT)
    default = native.worker_input_counts(campaign.processor(1, False), None)
    prewarm = native.prewarm_prompt_counts()
    record.update(
        abi=native.CONTROLLER_COUNTER_ABI,
        extension_sha256=_controller_hash(native.__file__),
        counts=dict(
            full_0_1_attempts=outcomes["attempts"],
            full_0_1_succeeded=outcomes["succeeded"],
            full_0_1_errors=outcomes["errors"],
            full_1_2_attempts=default["attempts"],
            full_1_2_succeeded=default["succeeded"],
            full_1_2_errors=default["errors"],
            prewarm_0_1=prewarm["target_1"],
            prewarm_1_2=prewarm["target_2"],
            unattributed=prewarm["unattributed"],
            other_inputs=sum(named.values()) - token,
        ),
    )
    return record


async def attest(engine, args, start, phase, previous, log):
    """Wait for the final terminal and its acknowledgement outside the meter."""
    if not campaign.need_coverage(vars(args)):
        return None
    deadline = now() + 15
    polls = 0
    reports, issues = [], []
    while True:
        polls += 1
        try:
            raw = await engine.collective_rpc(
                "get_omni_connector_coverage", timeout=max(0.1, deadline - now()), stage_ids=[0, 1, 2]
            )
        except (TimeoutError, asyncio.TimeoutError):
            log("coverage", phase=phase, reports=reports, polls=polls, issues=[*issues, "coverage RPC timed out"])
            raise
        if (
            not isinstance(raw, (list, tuple))
            or len(raw) != 3
            or any(not isinstance(stage, (tuple, list)) or len(stage) != 1 for stage in raw)
        ):
            raise RuntimeError("Expected coverage for a single rank on all three stages")
        reports = [stage[0] for stage in raw]
        issues = campaign.coverage_errors(
            vars(args),
            start["scope"],
            start["extension_sha256"],
            reports,
            previous["reports"] if previous is not None else None,
            getattr(args, phase, 0),
        )
        if not issues or now() >= deadline:
            controller = None
            if not issues:
                try:
                    controller = controller_snapshot()
                except (AttributeError, KeyError, TypeError, ValueError, OSError) as error:
                    issues.append(f"unavailable controller coverage: {error}")
                else:
                    issues.extend(
                        campaign.controller_errors(
                            vars(args),
                            start,
                            controller,
                            previous["controller"] if previous is not None else None,
                            getattr(args, phase, 0),
                        )
                    )
            sample = dict(reports=reports, controller=controller)
            log("coverage", phase=phase, polls=polls, issues=issues, **sample)
            if issues:
                raise RuntimeError(f"Failed {phase} coverage: {issues}")
            return sample
        await asyncio.sleep(0.05)


async def benchmark(args, log):
    import torch

    from vllm_omni.entrypoints.async_omni import AsyncOmni
    from vllm_omni.model_extras.multimodal_chat import build_multimodal_prompt

    scope = uuid.uuid4().hex
    deploy, fingerprint = deployment(args, scope)
    start_record = metadata(args, scope, fingerprint)
    if args.campaign == "full":
        start_record["controller_pid"] = os.getpid()
        start_record["record_type"] = "full_payload" if args.full_payload else "streaming"
        if args.backend in ("rust", "rust_full") and not args.smoke and not campaign.valid_build(start_record):
            raise ValueError("Missing or mismatched native release manifest; run qwen3_campaign.py --record-build")
    log("start", **start_record)
    kwargs = {"revision": args.model_revision} if args.model_revision and not Path(args.model).is_dir() else {}
    engine = AsyncOmni(model=args.model, deploy_config=deploy, stage_init_timeout=960, **kwargs)
    sample = args.output_dir / "sample.wav"

    async def request(phase, i, start):
        prompt = build_multimodal_prompt("qwen3_omni_moe", "text", question=QUESTION, use_tts=True)
        prompt["modalities"] = ["text", "audio"]
        rid = f"{phase}-{i}-{scope[:8]}"
        rng = random.Random(args.seed + i)
        text, audio, arrivals, delivered, delayed, lengths = [], [], [], [], [], []
        sr = 24000
        # AsyncOmni coerces default sampling parameters to DELTA and drains
        # all tensors in each event. Coalesced tensors share one arrival.
        async for msg in engine.generate(
            prompt=prompt, request_id=rid, sampling_params_list=None, output_modalities=["text", "audio"]
        ):
            at = now() - start
            if msg.final_output_type == "text":
                text.append(msg.outputs[0].text)
            elif msg.final_output_type == "audio":
                mm = msg.outputs[0].multimodal_output
                if not mm or "audio" not in mm:
                    continue
                sr = sample_rate(mm.get("sr", sr))
                value = mm["audio"]
                pieces = value if isinstance(value, list) else [value]
                chunks = [v.reshape(-1) for v in pieces if torch.is_tensor(v) and v.numel()]
                if not chunks:
                    continue
                audio.extend(chunks)
                lengths.append([v.numel() for v in chunks])
                arrivals.append(at)
                inject = phase == "c1" and rng.random() < 0.2
                delayed.append(inject)
                if inject and args.inject_ms:
                    await asyncio.sleep(args.inject_ms / 1000)
                delivered.append(now() - start if inject and args.inject_ms else at)
        e2e = now() - start
        if not audio or sr <= 0:
            raise ValueError("No audio")
        wav = torch.cat(audio).detach().float().cpu().numpy()
        if not np.isfinite(wav).all() or np.abs(wav).max() < 1e-5:
            raise ValueError("Nonfinite or silent audio")
        if phase != "warmup" and not sample.exists():
            sf.write(sample, wav, sr)
        log(
            "request",
            phase=phase,
            index=i,
            id=rid,
            start=start,
            arrivals=arrivals,
            delivered=delivered,
            delayed=delayed,
            e2e=e2e,
            sr=sr,
            lengths=lengths,
            samples=len(wav),
            text="".join(text),
            audio_sha256=hashlib.sha256(wav.tobytes()).hexdigest(),
        )
        return delivered, e2e

    async def measure(phase, count, limit):
        meter = Meter(scope, args.mode)
        slots = asyncio.Semaphore(limit)
        failures = cancellations = saturated = 0
        active = peak = 0
        closed_loop = args.campaign == "full"
        lag = [0.0] * count

        async def offered(i):
            nonlocal failures, cancellations, saturated, active, peak
            due = origin + i / args.rate if limit > 1 and not closed_loop else None
            if due is not None and due > now():
                await asyncio.sleep(due - now())
            if due is not None and slots.locked():
                saturated += 1
            async with slots:
                active += 1
                peak = max(peak, active)
                start = now() if due is None else due
                lag[i] = now() - start
                try:
                    return await asyncio.wait_for(request(phase, i, start), timeout=args.request_timeout)
                except Exception as exc:
                    failures += 1
                    cancellations += int(isinstance(exc, asyncio.TimeoutError))
                    log("error", phase=phase, index=i, error=repr(exc)[:500])
                    return None
                finally:
                    active -= 1

        try:
            pss_before = meter.pss()
            before = meter.cpu()
            origin = now()
            results = await asyncio.gather(*(offered(i) for i in range(count)))
            wall = now() - origin
            cpu = {pid: total - before[pid] for pid, total in meter.cpu().items()}
        finally:
            memory = meter.finish()
        ok = [r for r in results if r is not None]
        gaps = [b - a for ts, _ in ok for a, b in zip(ts, ts[1:])]
        log(
            "summary",
            phase=phase,
            offered=count,
            ok=len(ok),
            failures=failures,
            cancellations=cancellations,
            saturated_arrivals=saturated,
            wall=wall,
            throughput=len(ok) / wall,
            start_lag_s=lag,
            gaps=len(gaps),
            gap_p99=p99(gaps),
            ttfa_p99=p99([ts[0] for ts, _ in ok]),
            e2e_p99=p99([end for _, end in ok]),
            cpu_s=cpu,
            cpu_per_success=sum(cpu.values()) / len(ok) if ok else None,
            exploratory=len(gaps) < 100,
            **(dict(gap_reason="not_applicable") if closed_loop and not gaps else {}),
            pss_before=pss_before,
            pss_after=meter.pss(),
            **(dict(load_model="closed_loop", origin=origin, limit=limit, peak_inflight=peak) if closed_loop else {}),
            **memory,
        )
        if failures:
            raise RuntimeError(f"{phase} had {failures} failed requests")

    try:
        await verify(engine, args, scope, log)
        reports = await attest(engine, args, start_record, "startup", None, log)
        for i in range(args.warmup):
            await asyncio.wait_for(request("warmup", i, now()), timeout=args.request_timeout)
        reports = await attest(engine, args, start_record, "warmup", reports, log)
        if args.c1:
            await measure("c1", args.c1, 1)
            reports = await attest(engine, args, start_record, "c1", reports, log)
        if args.c8:
            await measure("c8", args.c8, 8)
            await attest(engine, args, start_record, "c8", reports, log)
    finally:
        engine.shutdown()
    log("complete")


def main():
    args = parse_args()
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    os.environ["VLLM_OMNI_CONNECTOR_BACKEND"] = args.backend
    flag = "VLLM_OMNI_CONNECTOR_TRIPWIRES"
    if args.tripwires:
        os.environ[flag] = "1"
    else:
        os.environ.pop(flag, None)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "results.jsonl").open("x") as out:

        def log(kind, **values):
            print(json.dumps({"kind": kind, "t": now(), **values}, default=str), file=out, flush=True)

        asyncio.run(benchmark(args, log))


if __name__ == "__main__":
    main()

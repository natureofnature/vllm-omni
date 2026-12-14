# Omni-DuplexEval timing checks on Ascend A3

Each service handled two separate invocations on PR_correction sample 3, each with concurrency 1 and zero automatic warmups. The first invocation is in `cold/` and the repeat on the same running service is in the parent folder. The video is 30 seconds long. The question track lasts 30.040792 seconds, so padding the last partial second gives 31 MiniCPM units. The two models exercise different turn policies and counters. These samples verify the instrumentation. They give no estimate of relative backend or model performance.

| Folder | vLLM-Omni commit | Model revision | Hardware |
|---|---|---|---|
| qwen | d1a2bca073bb2df7fe53e752fffe4abf6222ebf6 | Qwen/Qwen3-Omni-30B-A3B-Instruct @ 26291f793822fb6be9555850f06dfe95f2d7e695 | 3 × Ascend 910, 64 GiB each, Thinker TP2 and shared Talker/Code2Wav |
| minicpm | c223c25b7e856c5a79c4ab00ce13d364c49277f0 | openbmb/MiniCPM-o-4_5 @ d59117d19ddb8a28a62f1b5f4e3b34ac48d510a4 | 1 × Ascend 910, 64 GiB, two Code2Wav replicas |

Runtime image `ascend/vllm-omni:v0.35.0rc1-a3`. Python 3.12, vLLM 0.35.0+empty, torch 2.13.0+cpu, torch-npu 2.13.0.post1, vllm-ascend 0.30.0.post2.dev232+ge1ee54b6c. Each container uses the listed checkout's vllm_omni package for both the server and client. The server and benchmark share the container loopback interface. Each server sees only its assigned device IDs via ASCEND_RT_VISIBLE_DEVICES.

## Check the exported numbers locally

```bash
for run in qwen/cold qwen minicpm/cold minicpm; do python3 verify.py "$run"; done
```

The check uses the Python standard library to recompute percentiles from client timestamps. Each folder contains the benchmark result, generated PCM16 WAV and trace. The first trace entry gives the append send times and output sample rate. Subsequent lines preserve server event types, reply IDs, text deltas when emitted, and terminal events. Qwen packet byte counts delimit the audio chunks in the WAV. MiniCPM records audio events and the concatenated WAV. Its deadline metric uses processed unit receipts and a one-second period. Only the clip units contribute to the deadline count.

## Reproduce

1. Use the pinned model snapshots and Hothan/Omni-DuplexEval revision `de63329f76daa5e0c604363ef6a2c383dfba45f6` in the Hugging Face cache. With PyArrow 21.0.0 run `python extract.py` to materialize the clip under `/bench/clip`. The input video SHA256 is `47f9b2cc65cf0e14e7b9044fb0937d588ebb0b01056351ad47ad5dfb7f8b3264` and question audio SHA256 is `ffceb413bf9d7b8fda01efd835b9a25f52c4c3fae6d3314ce11be445781e9151`.
2. Put the Qwen checkout at `/bench/a` or MiniCPM checkout at `/bench/b`. Copy that folder's deploy.yaml, serve.sh and bench.sh into its checkout. Place capture.py at /bench/capture.py.
3. Run `bash serve.sh` and `bash bench.sh` in separate terminals inside the container. The latter waits for model readiness. The launcher runs the installed vllm CLI and retains the existing event collector for export at exit. Timing, decoding and metric calculations run in the checked-out code. For a plain run replace `python ../capture.py` with `vllm`.

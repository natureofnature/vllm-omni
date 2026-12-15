# PersonaPlex WebUI GPU results for #8761

All three sessions ran on 2026-12-15 UTC using vLLM-Omni `13b4d62e2f7c78ca75900fb31d9b5660ad7bac66` rebased on `8f5d0191c4204a01c4399c1d442937b2c67a054a`. The installed runtime and local source files matched the hashes in [manifest.txt](manifest.txt).

| Run | Input frames | Output chunks | Audio (s) | Nonempty text deltas | Close acknowledgement |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Browser 1](browser1/) | 232 | 230 | 18.40 | 46 | 940 ms |
| [Browser 2](browser2/) | 202 | 201 | 16.08 | 30 | 802 ms |
| [Direct cancellation](direct/) | 232 | 231 | 18.48 | 46 | 1 ms |

The file-backed microphone asked “What is the capital city of France?” All three sessions returned Paris in the native captions and spoken audio, checked separately with faster-whisper-small at `536b0662742c02347bc0e980a01041f333bce120`. Every audio and caption delta in each session shared one response ID. Both browsers displayed two caption rows and received `session.closed`.

Browser 1 and the direct run returned `it'` twice where the offline ASR heard `it's`. The display preserved the returned text. Screenshots of the browser sessions over SSH show playback underruns of 2,325 and 2,347 ms. The WAV files contain the received audio chunks in order. They do not capture speaker playback gaps.

The direct client sent the first browser's original float32 microphone frames to the GPU host's loopback WebSocket at 80 ms intervals, then sent `response.cancel` and `session.close`. The final transcript matched the concatenated deltas including leading whitespace, followed by a cancelled response and a close acknowledgement.

## Environment and verification

One NVIDIA L20X, vLLM 0.35.0, PyTorch 2.14.0+cu130, Transformers 5.22.2, `nvidia/personaplex-7b-v1` at `fdaf4090a61cb315c138a1faee287ffd6c716309`, repository `vllm_omni/deploy/personaplex.yaml`, 900 s stage and 1500 s overall startup limits. Chromium 156 used an eSpeak NG file with the shared WebUI, `personaplex-native`, the default teacher prompt and NATF2.pt. Sessions used the deployed sampling defaults with no client seed override.

- Each directory contains input.wav (float32 input converted to PCM16), assistant.wav (concatenated output PCM16), caption.txt, events.jsonl, summary.json and asr.json. The trace retains timing, response IDs, caption text, chunk offsets, output hashes and terminal events.
- Run `python3 verify.py` here to check the revision, audio boundaries, hashes, response IDs, text and cancellation.
- From the vllm-omni checkout at the tested commit, run `node /path/to/evidence/replay.cjs` to replay the browser traces against the profile and check each caption row.

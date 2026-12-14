# PersonaPlex WebUI GPU results for #8761

All three runs used the [same commit](https://github.com/natureofnature/vllm-omni/commit/ae3feb0a248ac2f9032fc0b74ecba6654b5be818) `ae3feb0a248ac2f9032fc0b74ecba6654b5be818` on 2026-12-14. The server was built from a git archive of that revision. The installed plugin, data plane, realtime projection and YAML matched [the local SHA-256 manifest](manifest.txt). The wheel metadata was `0.35.0.dev0+gae3feb0a2`. The module version string fell back to `dev` because the archive lacked a generated version file.

|Run|Input frames|Audio chunks|Output seconds|Nonempty text deltas|Close acknowledgement|
|---|---:|---:|---:|---:|---|
|[Browser 1](browser1/)|232|208|16.64|30|Missing at the one-second UI deadline|
|[Browser 2](browser2/)|202|201|16.08|24|604 ms|
|[Direct cancellation](direct/)|232|231|18.48|30|1 ms|

The English input was “What is the capital city of France?” All three calls answered Paris. Each response used the same ID for audio and text. Both browser calls displayed two rows that match the streamed words. Both screenshots show playback underruns over the SSH tunnel. Browser 1 failed its close assertion. Browser 2 passed it without changing the timeout. The recordings preserve the PCM bytes received before disconnect.

The direct test sent the first call's input frames to the GPU host's loopback WebSocket at 80 ms intervals. It sent `response.cancel`, checked that the terminal transcript exactly matched the concatenated deltas and observed `response.done` with status `cancelled` followed by `session.closed`.

## Environment and verification

One NVIDIA L20X, vLLM 0.35.0, PyTorch 2.14.0+cu130, Transformers 5.22.2, `nvidia/personaplex-7b-v1` at `fdaf4090a61cb315c138a1faee287ffd6c716309`, repository `vllm_omni/deploy/personaplex.yaml`, 900 s stage and 1500 s overall startup limits. Chromium 156 used a file-backed eSpeak NG microphone, the shared WebUI with the `personaplex-native` profile, the default teacher prompt and NATF2.pt. Sessions used the deployed sampling defaults without a client seed override.

- Each directory contains input.wav (float32 input converted to PCM16), assistant.wav (concatenated output PCM16), caption.txt, events.jsonl, summary.json and an independent offline ASR transcript from faster-whisper small. Both WAVs are mono at 24 kHz. Browser directories also include display.txt and webui.png. Event traces omit binary payloads and retain output chunk hashes and sample offsets.
- Run `python3 verify.py` here to check the revision, audio boundaries, hashes, response IDs, text and cancellation. The script reports browser close status separately.
- From the vllm-omni checkout at the tested commit, run `node /path/to/evidence/replay.cjs` to replay the two browser traces against the profile and check each caption row.

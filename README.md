# PersonaPlex WebUI streaming check for vllm-project/vllm-omni#8761

Candidate `952a2e17d341ba295203c884e0a2f52a6a86f6bc` on 2026-12-14. Run `python3 verify.py` in this directory. It checks sample counts, output chunk hashes, response ID consistency and the displayed words against the transcript stream. It reports close acknowledgements separately.

|Run|Input frames|Output (s)|Nonempty caption deltas|Close acknowledgement|Reply|
|---|---:|---:|---:|---|---|
|live1|226|18.00|61|791 ms|Social advice|
|live2|256|20.40|25|Missing|Greeting|
|live3|238|18.56|43|Missing|Paris|
|live4|224|17.36|32|Missing|Paris|
|diag5|226|18.00|54|1,163 ms|Activity suggestions|

The four live calls used the committed app with a one-second close timeout. The close assertion failed for live2 through live4. The extracted partial recordings preserve exactly what arrived before disconnect. For diag5 only, Playwright intercepted the app script and increased the close timeout to five seconds. There was no repository edit. A separate direct WebSocket client on the GPU host replayed the 224 input frames from live4 at their captured send times. The server returned 223 PCM chunks and acknowledged close in 7 ms. See replay.log.

Chromium 156 used an eSpeak NG English WAV via a file-backed microphone. The first two calls asked “Hello! What is the capital of France?” at different offsets. The other calls asked “What is the capital city of France?” The profile used its default teacher prompt and NATF2.pt voice. Each call ran through the local WebUI proxy over an SSH tunnel to one NVIDIA L20X with the repository PersonaPlex recipe and longer startup timeouts. See summary.json in each directory for model and package versions.

- input.wav contains the browser input converted from float32 to 24 kHz mono PCM16. assistant.wav concatenates the server's 24 kHz PCM16 output. Playback underruns appeared in Chromium. These files describe the wire audio, without speaker output or network gaps.
- caption.txt joins server deltas. display.txt and webui.png capture the WebUI just before hang-up. The comparison ignores row headings and whitespace.
- events.jsonl keeps relative times, event types, response IDs, text, sample offsets and output chunk hashes. It omits raw audio payloads. The diagnostic uses the same format.
- asr.json contains an independent CPU transcription of the two WAV files with faster-whisper small, int8 and English VAD. These transcriptions can differ in spelling and timing. They were generated after the calls. The UI obtains its captions from the model.
- The prompts and generated audio vary in relevance. These checks exercise caption delivery and audio transport. They do not measure model accuracy or physical microphone and speaker quality.

## Replay on the cache fix

From the root of vllm-omni at `5e74457467dfd68f193b8105e160cc3466af2a6e`, run `node /path/to/evidence/replay.cjs`. This reconstructs the audio deltas from each output WAV and passes them with the captured transcript deltas to the WebUI profile. All five recordings matched the two displayed rows and the original caption text. The recordings themselves came from `952a2e17d`. The terminal transcript on cancellation is covered separately by `test_talker_captions_do_not_consume_stage0_or_close_the_audio_response`.

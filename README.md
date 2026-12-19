# AURA v2 C8 experiment

The WAV files contain model-generated audio from the AURA v2 duplex service.
Each outputs.json includes its matching model text, packet arrival offsets (ms),
packet sizes (bytes), and SHA-256. Concatenate the received 24 kHz mono PCM16
chunks in order to obtain the WAV payload. No source video or user audio is
included. ID 0 was the first scored video. ID 90 was selected for silence
diagnostics. A silent turn has no corresponding audio file.

## Reproduction

Use a disposable, editable checkout of the candidate, vLLM 0.35.0, PyArrow,
FFmpeg and the normal AURA dependencies. Set EVIDENCE to the root of this
evidence tree, DUPLEX to Hothan/Omni-DuplexEval at
de63329f76daa5e0c604363ef6a2c383dfba45f6, and MEDIA to the local OmniInteract
data directory containing 1q1a/videos/0001.mp4, its annotations and question WAVs.
Use the existing cluster scheduler to obtain two dedicated GPUs for each pair.

From the vllm-omni checkout, prepare the question-only media once. The first
patch avoids an extra empty commit in the annotation-clock benchmark, and
the second collects Stage 1 draft counts on a single Linux x86-64 replica.
Both are benchmark instrumentation outside the PR. The measured client loaded
its patched OmniInteract module from a separate directory.

```bash
set -eu
git apply "$EVIDENCE/drain.patch" "$EVIDENCE/observer.patch"
cp "$EVIDENCE/aura_bench_counts.py" vllm_omni/core/sched/
python "$EVIDENCE/prepare.py" "$DUPLEX"
```

For each pair use a fresh AURA_RUN_DIR, shared by both terminals. For each
arm set METHOD to baseline or dflash in both terminals. Start a fresh service
for each arm. Stop it after replay, then switch methods on the same devices.
Use opposite orders on two pairs of GPUs.

```bash
export AURA_RUN_DIR="$HOME/aura-eval/pair-1"
export METHOD=baseline
python "$EVIDENCE/configure.py" "$METHOD"
python -m vllm_omni.entrypoints.cli.main serve aurateam/AURA_2 \
  --served-model-name aurateam/AURA_2 --omni --trust-remote-code \
  --deploy-config "$AURA_RUN_DIR/runs/$METHOD/deploy.yaml" \
  --host 127.0.0.1 --port 8091 --stage-init-timeout 1200 --init-timeout 1800
```

In the second terminal, after the service is healthy, use the same variables
and checkout. Pre-downloaded checkpoint paths were substituted for model IDs
in the measured runs. DFlash used the revision in the YAML. The public
replay instructions use the model IDs directly.

```bash
python "$EVIDENCE/replay.py" --media "$MEDIA" \
  --manifest "$EVIDENCE/pr/manifest.json" \
  --output "$AURA_RUN_DIR/runs/$METHOD/output" \
  --base-url http://127.0.0.1:8091 --concurrency 8
```

The first warmup session is excluded. P50 and P90 are over spoken replies.
First packet timing starts at commit. Client RTF starts at append and ends
at the final audio packet. Busy RTF uses the union of recorded server work
intervals. Sampling is the deployment default and outputs can vary. The
benchmark requires complete response pairing, successful sessions and RTF
coverage. Report silent cases separately. This workload adapts 120
PR_correction videos to AURA's turn protocol. It does not reproduce the
entire nightly evaluation.

## Measured runs

- Measured commit `199056c3a7976095eac3e8bd1ab228cd80aa0a77`. The pre-fix checkout at `6ca06f24c` failed structured configuration. Only turn-level speculation changed between timed arms. NVIDIA L20X (two per pair), driver 570.133.20, Torch 2.14.0, vLLM 0.35.0 MRv2, Transformers 5.25.1.
- E and F ran concurrently, then G and H ran concurrently. E and H ran DFlash first. F and G ran baseline first. Their DFlash arms each had one silent video, and F had an additional ambiguous commit timestamp. Neither F nor G enters the main timing claim. An earlier warmup of E baseline and F DFlash failed on a redundant commit before collecting measurements. All scored sessions used the same client-side drain fix.
- `run-data.json` contains all 960 case records. Match index 0001 to position 0 in `mini8` in `pr-ids.json`. The same 120 IDs were repeated. The `paired.json` bootstrap resamples whole videos in pairs with replacement 5,000 times, seed 42, then recomputes the pooled spoken-reply median. `sensitivity.py` provides a secondary equal-weight-per-video analysis ranking missing responses and ambiguous times last.
- `judgments.json` contains binary offline correction scores using Qwen2.5-VL-7B-Instruct at cc594898137f460bfe9f0759e9844b3ce807cfb5 and the repository's correction prompt, temperature 0.1, seed 42. Identical prompts share a verdict. Full text includes every spoken reply. Window text includes replies starting before the playback horizon and may include unplayed words at the end. Silent cases count as failures.
- The two WAV folders correspond to E/F and G/H. The F DFlash run has no WAV for ID 90 because there was no audio. No subjective evaluation was performed.

## Additional checks and limits

- `multi-turn.json` contains the regular-temperature checks for two failed cases. Each arm ran each case 36 times (2 serial sessions, 4 batches of 8 copies, 2 mixed batches). Speaker decisions use the Stage 1 token captured on the user question, after the prior visual commits. Control ID 248070 is silent and 248077 starts a reply. Both arms selected silent once for ID 90. Neither arm selected silent on ID 40. These diagnostics cannot reconstruct the two exact earlier decisions.
- `greedy.json` includes separate fixed-turn measurements at temperature zero, with extra scheduler and logits tracing disabled in the timed experiment. The initial baseline and K3 comparison differed in text tokens for PR 121 and questions 0 and 1 of math clip 0017 and question 1 of clip 0015. Swapping devices and recording logits changed the set of divergent cases. In the recorded comparison, ties or one-step margins explain the observed target argmax choices. The 15 turns include scene, speech, tool calls, five correction videos and six math questions. The single-frame checks establish token and control behavior only. They do not score long-video accuracy.
- In the ablation, E uses the normal prefix cache and a single draft token, F disables the prefix cache and uses three draft tokens. In the separate concurrent test, `shared` counts matching token sequences among eight DFlash responses compared with the set of baseline outputs for the same input. In the timed experiment, all DFlash arms instead used K3 with the usual prefix caching.
- The previous exploratory long-video test used another source revision and is outside the timed comparison here. Over-window audio increased from 3.90% to 16.42% there. The profile is experimental. No claim of unchanged output distribution, long-video equivalence, or improvement in every session is made.
- The full-history greedy probes in `greedy-turns.json` include 31 prior visual commits for ID 40 and two for ID 90. Both deployments produced the same 11 tokens including the respond and end markers for each question. The inputs were replayed at temperature zero. These are separate from the sampled measurements.

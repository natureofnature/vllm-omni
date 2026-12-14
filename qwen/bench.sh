set -e
cd /bench/a
export PYTHONPATH="$PWD:${PYTHONPATH:-}" OMP_NUM_THREADS=3
port=18643
until test -s /bench/clip/one.jsonl && curl -sf http://127.0.0.1:$port/v1/models >/dev/null;do sleep 5;done
mkdir -p out
python ../capture.py bench serve --omni --backend openai-realtime-duplex --endpoint /v1/realtime --base-url http://127.0.0.1:$port --model Qwen/Qwen3-Omni-30B-A3B-Instruct --dataset-name omni-duplex-eval --dataset-path /bench/clip/one.jsonl --duplex-eval-split PR_correction --duplex-eval-ids 3 --duplex-eval-mix question --duplex-eval-response-root "$PWD/out/responses" --num-prompts 1 --disable-shuffle --max-concurrency 1 --num-warmups 0 --ready-check-timeout-sec 0 --save-result --save-detailed --result-dir "$PWD/out" --result-filename result.json --duplex-metric-aggregation response --duplex-eval-turn-detection server_vad --duplex-eval-instructions "You are a real-time video assistant. Reply to the user's latest request briefly, in one or two spoken sentences, in the language the user speaks." >bench.log 2>&1

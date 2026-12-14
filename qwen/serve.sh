set -eu
cd /bench/a
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
unset HCCL_INTRA_ROCE_ENABLE
export OMP_NUM_THREADS=4
exec vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct --omni --host 127.0.0.1 --port 18643 --deploy-config "$PWD/deploy.yaml" --stage-init-timeout 1200 --init-timeout 1800  >server.log 2>&1

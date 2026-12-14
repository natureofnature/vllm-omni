set -eu
cd /bench/b
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4
exec vllm serve openbmb/MiniCPM-o-4_5 --omni --host 127.0.0.1 --port 18644 --deploy-config "$PWD/deploy.yaml" --stage-init-timeout 1200 --init-timeout 1800 --trust-remote-code >server.log 2>&1

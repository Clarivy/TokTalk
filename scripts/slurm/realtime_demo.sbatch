#!/bin/bash
#SBATCH --job-name=qwen-omni-realtime
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#
# Realtime talking-head demo (needs an 80 GB GPU for Qwen3-Omni in bf16).
#   sbatch [-A <account>] scripts/slurm/realtime_demo.sbatch
# Optional: MODEL_PATH=..., PORT=..., EXTRA_ARGS="--no-face"
source scripts/slurm/common.sh

PORT="${PORT:-8901}"
echo "Tunnel from your machine, then open http://localhost:${PORT}/ :"
echo "  ssh -N -L ${PORT}:$(hostname):${PORT} ${USER}@<login-node>"

python -u -m toktalk.realtime --model-path "${MODEL_PATH}" --host 0.0.0.0 --port "${PORT}" ${EXTRA_ARGS:-}

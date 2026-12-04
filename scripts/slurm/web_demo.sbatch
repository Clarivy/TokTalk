#!/bin/bash
#SBATCH --job-name=qwen-omni-web
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#
# Gradio demo (web_demo.py, adapted from Qwen3-Omni); set ENABLE_TOKTALK=1 for talking-head videos.
#   ENABLE_TOKTALK=1 sbatch [-A <account>] scripts/slurm/web_demo.sbatch
source scripts/slurm/common.sh

PORT="${PORT:-8901}"
TOKTALK_ARGS=()
[[ "${ENABLE_TOKTALK:-0}" == "1" ]] && TOKTALK_ARGS=(--enable-toktalk)
echo "Tunnel from your machine, then open http://localhost:${PORT}/ :"
echo "  ssh -N -L ${PORT}:$(hostname):${PORT} ${USER}@<login-node>"

python -u web_demo.py -c "${MODEL_PATH}" --use-transformers --generate-audio \
  --server-name 0.0.0.0 --server-port "${PORT}" "${TOKTALK_ARGS[@]}"

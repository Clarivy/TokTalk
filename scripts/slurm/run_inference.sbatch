#!/bin/bash
#SBATCH --job-name=qwen-omni-infer
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#
# One offline Qwen3-Omni run + TokTalk render of the reply.
#   PROMPT="Tell me a joke." sbatch [-A <account>] scripts/slurm/run_inference.sbatch
source scripts/slurm/common.sh

python -u scripts/run_inference.py --model-path "${MODEL_PATH}" --output-dir outputs \
  --prompt "${PROMPT:-Can you see and hear?}" --audio-output-only
TOKENS="$(ls -t outputs/*.audio_tokens.npy | head -n 1)"
python -u scripts/render_tokens.py "${TOKENS}" --output-dir outputs

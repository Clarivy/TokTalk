#!/bin/bash
#SBATCH --job-name=qwen-omni-bench
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#
# Streaming latency/throughput benchmark (see scripts/benchmark_streaming.py).
#   sbatch [-A <account>] scripts/slurm/benchmark.sbatch
source scripts/slurm/common.sh

python -u scripts/benchmark_streaming.py --model-path "${MODEL_PATH}" \
  --check-predictor --asr-check ${EXTRA_ARGS:-}

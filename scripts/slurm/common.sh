# Shared preamble for the sbatch scripts in this directory (sourced, not executed).
# Submit jobs from the repository root, e.g.:  sbatch scripts/slurm/realtime_demo.sbatch
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
mkdir -p logs outputs
# shellcheck disable=SC1091
source scripts/env.sh
set -u
# Qwen3-Omni checkpoint: $MODEL_PATH, else a local ./Qwen3-Omni-30B-A3B-Instruct, else the Hub id.
if [ -z "${MODEL_PATH:-}" ]; then
  if [ -d Qwen3-Omni-30B-A3B-Instruct ]; then MODEL_PATH=./Qwen3-Omni-30B-A3B-Instruct; else MODEL_PATH=Qwen/Qwen3-Omni-30B-A3B-Instruct; fi
fi
export MODEL_PATH
echo "=== $(hostname) | job ${SLURM_JOB_ID:-local} | $(date) ==="
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader || true

# Environment setup for this repository. Source it from bash or zsh:
#
#     source scripts/env.sh
#
# 1. Loads cluster modules when Lmod is available (defaults target the Alliance /
#    Compute Canada software stack; override with QWEN_OMNI_MODULES="...").
# 2. Activates the uv-managed virtualenv in <repo>/.venv (override: QWEN_OMNI_VENV).
# 3. Sources scripts/env.local.sh if present -- put machine-specific settings such
#    as HF_HOME there (the file is git-ignored).

if [ -n "${ZSH_VERSION:-}" ]; then
  eval '_qo_env_file="${(%):-%x}"'
else
  _qo_env_file="${BASH_SOURCE[0]}"
fi
QWEN_OMNI_ROOT="$(cd "$(dirname "${_qo_env_file}")/.." && pwd)"
export QWEN_OMNI_ROOT
unset _qo_env_file

if [ -z "${LMOD_CMD:-}" ] && [ -f /cvmfs/soft.computecanada.ca/config/profile/bash.sh ]; then
  # shellcheck disable=SC1091
  source /cvmfs/soft.computecanada.ca/config/profile/bash.sh
fi
if command -v module >/dev/null 2>&1; then
  _qo_modules="${QWEN_OMNI_MODULES:-python/3.11 ipykernel/2025a gcc arrow/21.0.0 openfst/1.8.4 opencv/4.12.0 cuda/12.2 cudacore/.12.2.2 StdEnv/2023 nodejs}"
  eval "module load ${_qo_modules}"  # eval: word-split identically in bash and zsh
  unset _qo_modules
fi

_qo_venv="${QWEN_OMNI_VENV:-${QWEN_OMNI_ROOT}/.venv}"
if [ -f "${_qo_venv}/bin/activate" ]; then
  # shellcheck disable=SC1091
  source "${_qo_venv}/bin/activate"
else
  echo "scripts/env.sh: no virtualenv at ${_qo_venv} (create one with 'uv venv && uv pip install -e .[all]')" >&2
fi
unset _qo_venv

if [ -f "${QWEN_OMNI_ROOT}/scripts/env.local.sh" ]; then
  # shellcheck disable=SC1091
  source "${QWEN_OMNI_ROOT}/scripts/env.local.sh"
fi

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

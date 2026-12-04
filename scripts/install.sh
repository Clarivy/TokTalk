#!/usr/bin/env bash
# Install the TokTalk package (+ realtime/demo extras) and nvdiffrast into the active venv.
#
#   source scripts/env.sh          # or activate your own environment
#   bash scripts/install.sh        # EXTRAS="realtime,demo,dev" by default
#
# nvdiffrast is installed from third_party/nvdiffrast when present (offline
# clusters), otherwise from GitHub. Set SKIP_NVDIFFRAST=1 if you do not need MP4
# rendering (the realtime demo renders in the browser and does not need it).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EXTRAS="${EXTRAS:-realtime,demo,dev}"
NVDIFFRAST_REF="${NVDIFFRAST_REF:-729261dc64c4241ea36efda84fbf532cc8b425b8}"

if [[ -z "${VIRTUAL_ENV:-}" ]]; then
  echo "Activate a virtualenv first (e.g. 'source scripts/env.sh')." >&2
  exit 1
fi

if command -v uv >/dev/null 2>&1; then
  PIP=(uv pip install)
else
  PIP=(python -m pip install)
fi

echo "Installing toktalk[${EXTRAS}] (editable) into ${VIRTUAL_ENV} ..."
"${PIP[@]}" -e "${ROOT}[${EXTRAS}]"

if [[ "${SKIP_NVDIFFRAST:-0}" != "1" ]] && ! python -c "import nvdiffrast.torch" 2>/dev/null; then
  if [[ -d "${ROOT}/third_party/nvdiffrast" ]]; then
    "${PIP[@]}" --no-build-isolation -e "${ROOT}/third_party/nvdiffrast"
  else
    "${PIP[@]}" --no-build-isolation "git+https://github.com/NVlabs/nvdiffrast.git@${NVDIFFRAST_REF}"
  fi
fi

python - <<'PY'
import importlib.util
import toktalk
print("toktalk", toktalk.__version__, "OK")
print("nvdiffrast:", "available" if importlib.util.find_spec("nvdiffrast") else "not installed (MP4 rendering disabled)")
PY

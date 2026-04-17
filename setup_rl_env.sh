#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${SCRIPT_DIR}/.venv"

if [[ ! -f "${VENV_DIR}/bin/activate" ]]; then
  echo "Missing virtualenv at ${VENV_DIR}" >&2
  exit 1
fi

source "${VENV_DIR}/bin/activate"
export MCPUNIVERSE_PYTHON="${VENV_DIR}/bin/python3"
export PYTORCH_ROCM_ARCH="${PYTORCH_ROCM_ARCH:-gfx942}"

exec python -m mcpuniverse.mcp.gateway \
  --config "${SCRIPT_DIR}/mcpuniverse/mcp/configs/server_list.json" \
  --mode sse \
  --servers rocm-tools \
  --port 8001

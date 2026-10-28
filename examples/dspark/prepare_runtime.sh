#!/usr/bin/env bash
# Reuse installed CANN/PyTorch ABI; never install into the shared environment.
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
DSPARK_RUNTIME=${DSPARK_RUNTIME:-/home/t00972278/dspark-runtime}
VLLM_SOURCE=${VLLM_SOURCE:-/workspace/vllm-023}
ASCEND_SOURCE=${ASCEND_SOURCE:-/workspace/vllm-ascend-023}
UV_BIN=${UV_BIN:-uv}
BASE_PYTHON=${BASE_PYTHON:-/usr/local/bin/python3.11}
command -v "$UV_BIN" >/dev/null || { echo 'Set UV_BIN to an installed uv executable.' >&2; exit 2; }
mkdir -p -- "$DSPARK_RUNTIME"
if [[ ! -d "$DSPARK_RUNTIME/vllm/.git" ]]; then
  git clone --shared --no-checkout "$VLLM_SOURCE" "$DSPARK_RUNTIME/vllm"
  git -C "$DSPARK_RUNTIME/vllm" checkout -b feature/dspark-online ca4f1b7a595c5266f841e828622c3a59a86ece9f
fi
if [[ ! -d "$DSPARK_RUNTIME/vllm-ascend/.git" ]]; then
  git clone --shared --no-checkout "$ASCEND_SOURCE" "$DSPARK_RUNTIME/vllm-ascend"
  git -C "$DSPARK_RUNTIME/vllm-ascend" checkout -b feature/dspark-online 1bcb4a4b926c1ca89d39fb6cf620d13fb8dcbb0e
fi
if [[ ! -x "$DSPARK_RUNTIME/vllm/.venv/bin/python" ]]; then
  "$UV_BIN" venv --python "$BASE_PYTHON" --system-site-packages "$DSPARK_RUNTIME/vllm/.venv"
fi
"$DSPARK_RUNTIME/vllm/.venv/bin/python" "$SCRIPT_DIR/prepare_runtime.py" \
  --root "$DSPARK_RUNTIME" --vllm-source "$VLLM_SOURCE" --ascend-source "$ASCEND_SOURCE"

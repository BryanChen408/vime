#!/usr/bin/env bash
# CPU numerical tests and real dependency imports use separate processes.
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
VIME_DIR=$(cd -- "${SCRIPT_DIR}/../.." && pwd)
export DSPARK_RUNTIME=${DSPARK_RUNTIME:-/home/t00972278/dspark-runtime}
PYTHON_BIN="$DSPARK_RUNTIME/vllm/.venv/bin/python"
[[ -x "$PYTHON_BIN" && -f "$DSPARK_RUNTIME/runtime.json" ]] || {
  echo 'Prepare DSPARK_RUNTIME with prepare_runtime.sh first.' >&2; exit 2;
}
export MEGATRON_DIR=${MEGATRON_DIR:-/workspace/Megatron-LM}
export MINDSPEED_DIR=${MINDSPEED_DIR:-/workspace/MindSpeed}
export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 VLLM_VERSION=0.23.0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$VIME_DIR:$MEGATRON_DIR:$MINDSPEED_DIR"
cd -- "$VIME_DIR"
bash "$SCRIPT_DIR/run-qwen36-35B-A3B-dspark-colocate-npu.sh" --cpu-preflight
CORE_TESTS=(
  tests/test_dspark_lifecycle.py tests/test_dspark_checkpoint_roundtrip.py
  tests/test_dspark_weight_sync.py tests/test_dspark_core.py tests/test_dspark_training.py
  tests/test_dspark_arguments.py tests/test_megatron_argument_validation.py
  tests/test_npu_weight_offloader.py tests/test_npu_training_state_offloader.py
  tests/test_npu_memory_handoff.py
  tests/unit/backends/megatron_utils/update_weight/test_update_weight_from_tensor.py
  tests/unit/backends/megatron_utils/update_weight/test_update_weight_from_distributed.py
  tests/unit/backends/vllm_utils/test_vllm_engine.py tests/test_weight_sync_hybrid.py
)
PYTHONPATH="$VIME_DIR/tests/dspark_cpu_bootstrap:$PYTHONPATH" TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
  "$PYTHON_BIN" -m pytest "${CORE_TESTS[@]}" -q -o addopts='' --tb=short
DSPARK_RUNTIME_TESTS=1 "$PYTHON_BIN" "$SCRIPT_DIR/cpu_guard.py" \
  tests/test_dspark_inference_runtime.py tests/test_dspark_launcher.py -q -o addopts='' --tb=short
"$PYTHON_BIN" "$SCRIPT_DIR/cpu_guard.py" \
  --confcutdir="$DSPARK_RUNTIME/vllm-ascend/tests/ut/spec_decode" \
  "$DSPARK_RUNTIME/vllm-ascend/tests/ut/spec_decode/test_dspark_online.py" -q -o addopts='' --tb=short

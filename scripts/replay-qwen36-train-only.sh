#!/usr/bin/env bash
# Run on the training node with 16 free NPUs and no existing local Ray cluster.
# DRY_RUN=1 prints the training command without starting Ray or loading CANN.
set -eo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
VIME_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "${VIME_ROOT}"

DUMP=${DUMP:-${VIME_ROOT}/output/polar_bridge/vime_debug_rollout_qwen36_polar_20260916-165305_0.pt}
HF_CKPT=${HF_CKPT:-/home/docker/Qwen3.6-35B-A3B-agentical-ascendc-hf-YaRN-525k-15020-bf16}
REF_LOAD=${REF_LOAD:-/home/docker/Qwen3.6-35B-A3B-agentical-ascendc-hf-YaRN-525k-15020_torch_dist}
SEQ_LENGTH=${SEQ_LENGTH:-395264}
FEAT_YARN=${FEAT_YARN:-1}
source "${SCRIPT_DIR}/models/qwen3.5-35B-A3B.sh"

DIAG_DIR=${DIAG_DIR:-${VIME_ROOT}/logs/train_only_replay_$(date +%Y%m%d-%H%M%S)}
# Explicit actor environment: Ray workers do not inherit the driver's diagnostics.
TRAIN_ENV=$(python3 - "${PROFILE_RANKS:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}" "${MEMORY_HISTORY_MAX_ENTRIES:-100000}" <<'PY'
import json
import sys
print(json.dumps({
    "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    "PROFILE_RANKS": sys.argv[1],
    "MEMORY_HISTORY_MAX_ENTRIES": sys.argv[2],
    "PROFILE_CONTENTS": "shapes,memory,stack",
}))
PY
)

# Debug replay does not support the online resource layout or Polar hooks.
unset RESOURCE_LAYOUT
TRAIN_ARGS=(
  "${MODEL_ARGS[@]}"
  --hf-checkpoint "${HF_CKPT}" --ref-load "${REF_LOAD}"
  --megatron-to-hf-mode raw --model-name qwen3_5moeforconditionalgeneration
  --optimization-level 0 --qwen-gdn-backend npu
  --actor-num-nodes 1 --actor-num-gpus-per-node 16 --num-gpus-per-node 16
  --debug-train-only --load-debug-rollout-data "${DUMP}"
  --rollout-function-path vime.rollout.forge_load.generate_rollout
  --eval-function-path vime.rollout.forge_load.generate_rollout
  --disable-rollout-global-dataset --no-polar-policy-transition-enabled
  --no-offload-train --no-offload-rollout
  --num-rollout "${NUM_ROLLOUT:-1}" --start-rollout-id 0
  --rollout-batch-size 16 --n-samples-per-prompt 8
  --global-batch-size "${GLOBAL_BATCH_SIZE:-128}" --use-dynamic-global-batch-size
  --reward-key score
  --custom-reward-post-process-path vime_bridge.reward_post_process.post_process_rewards
  --polar-trajectory-pg-floor 0.05
  --tensor-model-parallel-size "${TP:-1}" --pipeline-model-parallel-size "${PP:-2}"
  --context-parallel-size "${CP:-8}" --expert-model-parallel-size "${EP:-8}"
  --expert-tensor-parallel-size 1 --sequence-parallel
  --chunked-lm-head --log-probs-chunk-size 64
  --recompute-granularity full --recompute-method uniform --recompute-num-layers 1
  --use-dynamic-batch-size --max-tokens-per-gpu "${MAX_TOKENS_PER_GPU:-49408}"
  --seq-length "${SEQ_LENGTH}" --max-position-embeddings "${SEQ_LENGTH}"
  --rollout-max-context-len "${SEQ_LENGTH}" --rollout-max-response-len 32768
  --advantage-estimator grpo --entropy-coef 0.001 --eps-clip 0.2 --use-tis
  --optimizer adam --lr 5e-6 --lr-decay-style constant --weight-decay 0.1
  --adam-beta1 0.9 --adam-beta2 0.98
  --optimizer-cpu-offload --overlap-cpu-optimizer-d2h-h2d --use-precision-aware-optimizer
  --attention-dropout 0.0 --hidden-dropout 0.0
  --accumulate-allreduce-grads-in-fp32 --attention-softmax-in-fp32
  --attention-backend flash --use-flash-attn --no-gradient-accumulation-fusion
  --seed 1234
  --train-env-vars "${TRAIN_ENV}"
)
if [ "${MEMORY_HISTORY:-1}" = 1 ]; then
  TRAIN_ARGS+=(--record-memory-history --memory-recorder torch
    --memory-snapshot-dir "${DIAG_DIR}" --memory-snapshot-path snapshot.pickle
    --memory-snapshot-num-steps "${NUM_ROLLOUT:-1}")
fi
# Operator profiling holds extra metadata; keep it opt-in for memory reproduction.
if [ "${PROFILE_TRAIN:-0}" = 1 ]; then
  TRAIN_ARGS+=(--use-pytorch-profiler --profile-target train_actor
    --profile-step-start 1 --profile-step-end 2 --tensorboard-dir "${DIAG_DIR}/profile")
fi
# No --save/--save-hf/--save-interval: this replay does not write model checkpoints.
if [ "${DRY_RUN:-0}" = 1 ]; then
  printf '%q ' python3 "${VIME_ROOT}/train.py" "${TRAIN_ARGS[@]}" "$@"
  printf '\n'
  exit 0
fi
for item in "${DUMP}" "${HF_CKPT}/config.json" "${REF_LOAD}/latest_checkpointed_iteration.txt"; do
  if [ ! -f "${item}" ]; then
    echo "Missing replay input: ${item}" >&2
    exit 1
  fi
done

# Use the same Ascend runtime and GDN custom operators as the online launcher.
CANN_ROOT=${CANN_ROOT:-/usr/local/Ascend/cann}
source "${CANN_ROOT}/set_env.sh"
source /usr/local/Ascend/nnal/atb/set_env.sh
export ASCEND_OPP_PATH="${CANN_ROOT}/opp"
export ASCEND_HOME_PATH="${CANN_ROOT}" ASCEND_TOOLKIT_HOME="${CANN_ROOT}"
export ASCEND_CUSTOM_OPP_PATH=${ASCEND_CUSTOM_OPP_PATH:-/usr/local/Ascend/cann-9.0.0/opp/vendors/fla_npu_transformer}
if [ ! -f "${ASCEND_CUSTOM_OPP_PATH}/op_api/lib/libcust_opapi.so" ]; then
  echo "Missing GDN operator library under ${ASCEND_CUSTOM_OPP_PATH}" >&2
  exit 1
fi
export PYTHONPATH="/usr/local/lib/python3.11/site-packages:/workspace/Megatron-LM:${VIME_ROOT}:${CANN_ROOT}/python/site-packages:${CANN_ROOT}/opp/built-in/op_impl/ai_core/tbe:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="${CANN_ROOT}/opp/vendors/custom_transformer/op_api/lib:/usr/local/Ascend/ascend-toolkit/latest/opp/vendors/custom_transformer/op_api/lib:/usr/local/lib:/usr/local/lib64:${CANN_ROOT}/lib64:${LD_LIBRARY_PATH:-}"
export PATH="${CANN_ROOT}/bin:${PATH}"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export CUDA_DEVICE_MAX_CONNECTIONS=1 TASK_QUEUE_ENABLE=1 TORCHDYNAMO_DISABLE=1
export CPU_AFFINITY_CONF=${CPU_AFFINITY_CONF:-1} OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export QWEN36_CP_MODE=ulysses QWEN36_CAUSAL_CONV1D_IMPL=triton
export QWEN36_CHUNK_LMHEAD=${QWEN36_CHUNK_LMHEAD:-0}
export HCCL_BUFFSIZE=${HCCL_BUFFSIZE:-512}
export HCCL_CONNECT_TIMEOUT=${HCCL_CONNECT_TIMEOUT:-600} HCCL_EXEC_TIMEOUT=${HCCL_EXEC_TIMEOUT:-2400}
export HCCL_INTRA_ROCE_ENABLE=${HCCL_INTRA_ROCE_ENABLE:-0} HCCL_INTRA_PCIE_ENABLE=${HCCL_INTRA_PCIE_ENABLE:-1}
export HCCL_INTER_HCCS_DISABLE=${HCCL_INTER_HCCS_DISABLE:-false}
export HCCL_SOCKET_FAMILY=AF_INET HCCL_WHITELIST_DISABLE=1
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1 RAY_DEDUP_LOGS=0
export VIME_MEM_PROBE=1 VIME_EMPTY_CACHE_PER_STEP=1

REPLAY_NODE_IP=${REPLAY_NODE_IP:-80.48.5.56}
REPLAY_RAY_PORT=${REPLAY_RAY_PORT:-6465}
export VIME_HOST_IP="${REPLAY_NODE_IP}"
export no_proxy="${REPLAY_NODE_IP},127.0.0.1,localhost,${no_proxy:-}"
export NO_PROXY="${no_proxy}"
# Deliberately do not stop or clean up an existing training/inference cluster.
ray start --head --node-ip-address="${REPLAY_NODE_IP}" --port="${REPLAY_RAY_PORT}" \
  --num-gpus=16 --resources='{"NPU":16}' --include-dashboard=false \
  --temp-dir="${REPLAY_RAY_TEMP_DIR:-/tmp/ray_qwen36_train_replay}" --disable-usage-stats
export RAY_ADDRESS="${REPLAY_NODE_IP}:${REPLAY_RAY_PORT}"
LOG_FILE=${LOG_FILE:-${DIAG_DIR}/train.log}
mkdir -p "$(dirname -- "${LOG_FILE}")"
python3 "${VIME_ROOT}/train.py" "${TRAIN_ARGS[@]}" "$@" 2>&1 | tee "${LOG_FILE}"

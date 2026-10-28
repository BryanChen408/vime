#!/usr/bin/env bash
# Qwen3.6 policy + pretrained DSpark draft, one node / eight shared Ascend NPUs.
# Default: read-only preflight. See README.md for Ray setup, launch and resume.
set -euo pipefail

MODE=${1:---preflight}
if (( $# > 1 )); then echo 'Only one mode is accepted; configure via environment variables.' >&2; exit 2; fi
case "$MODE" in
  --config-only|--preflight|--cpu-preflight|--print-command|--run) ;;
  *) echo "Usage: $0 [--config-only|--preflight|--cpu-preflight|--print-command|--run]" >&2; exit 2 ;;
esac
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
VIME_DIR=$(cd -- "${SCRIPT_DIR}/../.." && pwd)
export VIME_DIR
# Explicit opt-in to the pinned, isolated inference dependencies.
if [[ -n ${DSPARK_RUNTIME:-} ]]; then
  DSPARK_RUNTIME=$(cd -- "$DSPARK_RUNTIME" && pwd)
  [[ -x "$DSPARK_RUNTIME/vllm/.venv/bin/python" && -f "$DSPARK_RUNTIME/runtime.json" ]] || {
    echo 'DSPARK_RUNTIME is not prepared; run prepare_runtime.sh first.' >&2; exit 2;
  }
  export PYTHON_BIN=${PYTHON_BIN:-$DSPARK_RUNTIME/vllm/.venv/bin/python}
  export PYTHONPATH="$DSPARK_RUNTIME/vllm:$DSPARK_RUNTIME/vllm-ascend${PYTHONPATH:+:$PYTHONPATH}"
fi
export PYTHON_BIN=${PYTHON_BIN:-python3}
export VLLM_USE_V2_MODEL_RUNNER=0
export MEGATRON_DIR=${MEGATRON_DIR:-/workspace/Megatron-LM}
export MINDSPEED_DIR=${MINDSPEED_DIR:-/workspace/MindSpeed}
export PYTHONPATH="${VIME_DIR}:${MEGATRON_DIR}:${MINDSPEED_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
export MODEL_DIR=${MODEL_DIR:-/home/docker/Qwen3.6-35B-A3B}
export DSPARK_MODEL=${DSPARK_MODEL:-/home/weight/Qwen3.6-35B-A3B-Dspark}
export POLICY_LOAD=${POLICY_LOAD:-/home/docker/Qwen3.6-35B-A3B_fused_torch_dist}
export DATA_PATH=${DATA_PATH:-/home/t00972278/dataset/dapo-math-17k/dapo-math-17k.jsonl}
export SAVE_DIR=${SAVE_DIR:-${VIME_DIR}/runs/dspark-qwen36-$(date -u +%Y%m%dT%H%M%SZ)}
export RESUME_FROM=${RESUME_FROM:-}
export ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
export RAY_ADDRESS=${RAY_ADDRESS:-127.0.0.1:16379}
# These must match the environment of the dedicated Ray head (see README).
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
export SLIME_SCRIPT_TRAIN_BACKEND=megatron
export PYTHONUNBUFFERED=1
export VLLM_VERSION=${VLLM_VERSION:-0.23.0}
export VLLM_ASCEND_ENABLE_NZ=${VLLM_ASCEND_ENABLE_NZ:-0}
export QWEN36_CAUSAL_CONV1D_IMPL=${QWEN36_CAUSAL_CONV1D_IMPL:-triton}
export PYTORCH_NPU_ALLOC_CONF=${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}
export HCCL_HOST_SOCKET_PORT_RANGE=${HCCL_HOST_SOCKET_PORT_RANGE:-60000-60050}
export HCCL_NPU_SOCKET_PORT_RANGE=${HCCL_NPU_SOCKET_PORT_RANGE:-61000-61050}
export HCCL_CONNECT_TIMEOUT=${HCCL_CONNECT_TIMEOUT:-600}
export HCCL_EXEC_TIMEOUT=${HCCL_EXEC_TIMEOUT:-2400}
export HCCL_BUFFSIZE=${HCCL_BUFFSIZE:-512}
export DISABLE_L2_CACHE=${DISABLE_L2_CACHE:-1}
export WANDB_MODE=${WANDB_MODE:-disabled}
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
# Internal Ray/vLLM traffic must use the local network.
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
export NO_PROXY="${NO_PROXY:-127.0.0.1,localhost}"
export no_proxy="$NO_PROXY"
# The migration baseline uses the policy's default RoPE, not the optional YaRN experiment.
export FEAT_YARN=0
source "${VIME_DIR}/scripts/models/qwen3.5-35B-A3B.sh"

SPECULATIVE_CONFIG=$("$PYTHON_BIN" -c 'import json,os; print(json.dumps({"method":"dspark","model":os.environ["DSPARK_MODEL"],"num_speculative_tokens":8}))')
CKPT_ARGS=(--load "$POLICY_LOAD" --finetune --no-load-optim --no-load-rng --start-rollout-id 0)
if [[ -n "$RESUME_FROM" ]]; then CKPT_ARGS=(--load "$RESUME_FROM"); fi
TRAIN_ARGS=(
  --train-backend megatron --actor-num-nodes 1 --actor-num-gpus-per-node 8
  --num-gpus-per-node 8 --colocate --offload-train --offload-rollout
  --rollout-num-gpus 8 --rollout-num-gpus-per-engine 8
  "${MODEL_ARGS[@]}"
  --qwen-gdn-backend npu --optimization-level 0 --bf16
  --hf-checkpoint "$MODEL_DIR" --megatron-to-hf-mode raw --ckpt-format torch_dist
  "${CKPT_ARGS[@]}" --save "$SAVE_DIR" --save-interval "${SAVE_INTERVAL:-2}"
  --prompt-data "$DATA_PATH" --input-key prompt --label-key label --apply-chat-template
  --rollout-shuffle --rm-type deepscaler --rollout-backend vllm
  --num-rollout "${NUM_ROLLOUT:-2}" --rollout-batch-size "${ROLLOUT_BATCH_SIZE:-8}"
  --n-samples-per-prompt "${N_SAMPLES_PER_PROMPT:-2}" --global-batch-size "${GLOBAL_BATCH_SIZE:-8}"
  --rollout-max-response-len "${ROLLOUT_MAX_RESPONSE_LEN:-1024}"
  --rollout-max-prompt-len "${ROLLOUT_MAX_PROMPT_LEN:-2048}" --rollout-temperature 1 --balance-data
  --advantage-estimator grpo --kl-coef 0 --kl-loss-coef 0 --entropy-coef 0
  --eps-clip 0.2 --eps-clip-high 0.28
  --optimizer adam --lr "${LR:-1e-6}" --lr-decay-style constant
  --weight-decay 0.1 --adam-beta1 0.9 --adam-beta2 0.98
  --optimizer-cpu-offload --overlap-cpu-optimizer-d2h-h2d --use-precision-aware-optimizer
  --tensor-model-parallel-size 1 --pipeline-model-parallel-size 1 --context-parallel-size 1
  --expert-model-parallel-size 8 --expert-tensor-parallel-size 1
  --recompute-granularity full --recompute-method uniform --recompute-num-layers 1
  --use-dynamic-batch-size --max-tokens-per-gpu "${MAX_TOKENS_PER_GPU:-4096}"
  --micro-batch-size 1 --seq-length "${MAX_MODEL_LEN:-4096}" --max-position-embeddings 262144
  --log-probs-chunk-size 256 --attention-dropout 0 --hidden-dropout 0
  --attention-softmax-in-fp32 --attention-backend flash --use-flash-attn
  --no-gradient-accumulation-fusion --distributed-timeout-minutes 60
  --update-weight-buffer-size "${UPDATE_WEIGHT_BUFFER_SIZE:-268435456}"
  --vllm-hf-overrides "$QWEN36_VLLM_HF_OVERRIDES"
  --vllm-enable-sleep-mode --vllm-enforce-eager
  --vllm-gpu-memory-utilization "${VLLM_MEMORY_UTILIZATION:-0.45}"
  --vllm-max-model-len "${MAX_MODEL_LEN:-4096}" --vllm-max-num-seqs "${MAX_NUM_SEQS:-8}"
  --vllm-speculative-config "$SPECULATIVE_CONFIG"
  --dspark-pretrained-model "${DSPARK_MODEL}/model.safetensors"
  --dspark-block-size 8 --dspark-num-draft-layers 5 --dspark-target-layer-ids 1 9 19 29 36
  --dspark-mask-token-id 248077 --dspark-markov-rank 256 --dspark-markov-head-type vanilla
  --dspark-intermediate-size 6144 --dspark-rotary-base 10000000
  --dspark-num-anchors "${DSPARK_NUM_ANCHORS:-32}"
  --dspark-ce-loss-alpha 0.5 --dspark-l1-loss-alpha 0.5 --dspark-confidence-head-alpha 0.1
  --dspark-loss-decay-gamma 4 --dspark-draft-loss-weight 1
)
case "${FREEZE_POLICY:-1}" in
  1) TRAIN_ARGS+=(--dspark-freeze-policy) ;;
  0) ;;
  *) echo 'FREEZE_POLICY must be 0 or 1' >&2; exit 2 ;;
esac
cd "$VIME_DIR"
exec "$PYTHON_BIN" "${SCRIPT_DIR}/launch.py" "$MODE" -- "${TRAIN_ARGS[@]}"

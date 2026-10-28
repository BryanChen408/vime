"""Read-only launch checks and explicit single-node DSpark execution.

Configuration checks do not import torch, initialize Ray or allocate a model.
Dependency checks/CLI parsing do not establish process groups or launch workers.
"""

import argparse
import importlib
import importlib.util
import json
import math
import os
import shlex
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from vime.utils.dspark import add_dspark_arguments, validate_dspark_args  # noqa: E402


def read_json(path):
    return json.loads(Path(path).read_text())


def parse_config(argv):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    add_dspark_arguments(parser)
    integer_fields = (
        "hidden-size",
        "vocab-size",
        "num-layers",
        "tensor-model-parallel-size",
        "pipeline-model-parallel-size",
        "context-parallel-size",
        "expert-model-parallel-size",
        "expert-tensor-parallel-size",
        "actor-num-nodes",
        "actor-num-gpus-per-node",
        "rollout-num-gpus",
        "rollout-num-gpus-per-engine",
        "rollout-batch-size",
        "n-samples-per-prompt",
        "global-batch-size",
        "num-rollout",
        "save-interval",
        "rollout-max-prompt-len",
        "rollout-max-response-len",
        "vllm-max-model-len",
        "max-tokens-per-gpu",
        "update-weight-buffer-size",
        "vllm-max-num-seqs",
        "seq-length",
    )
    for field in integer_fields:
        parser.add_argument("--" + field, type=int, required=True)
    for field in ("hf-checkpoint", "load", "save", "prompt-data", "megatron-to-hf-mode", "ckpt-format"):
        parser.add_argument("--" + field, required=True)
    parser.add_argument("--vllm-speculative-config", type=json.loads, required=True)
    parser.add_argument("--vllm-gpu-memory-utilization", type=float, required=True)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--finetune", action="store_true")
    args, _ = parser.parse_known_args(argv)
    for field in integer_fields:
        if getattr(args, field.replace("-", "_")) <= 0:
            raise ValueError(f"{field} must be positive")
    if not 0 < args.vllm_gpu_memory_utilization < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        raise ValueError("Require 0 < VLLM_MEMORY_UTILIZATION < 1 and finite LR > 0")
    expected = dict(
        hidden_size=2048,
        vocab_size=248320,
        num_layers=40,
        actor_num_nodes=1,
        actor_num_gpus_per_node=8,
        rollout_num_gpus=8,
        rollout_num_gpus_per_engine=8,
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        context_parallel_size=1,
        expert_model_parallel_size=8,
        expert_tensor_parallel_size=1,
    )
    for key, value in expected.items():
        if getattr(args, key) != value:
            raise ValueError(f"This Qwen3.6 launch requires {key}={value}")
    devices = os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(",")
    if len(devices) != 8 or len(set(devices)) != 8 or any(not d.isdigit() for d in devices):
        raise ValueError("ASCEND_RT_VISIBLE_DEVICES must contain eight distinct integer IDs")
    samples = args.rollout_batch_size * args.n_samples_per_prompt
    if samples % args.global_batch_size or args.global_batch_size % 8 or args.n_samples_per_prompt < 2:
        raise ValueError("Require samples-per-prompt >= 2, rollout samples divisible by GBS, and GBS divisible by DP8")
    if args.rollout_max_prompt_len + args.rollout_max_response_len > args.vllm_max_model_len:
        raise ValueError("Prompt + response limits exceed MAX_MODEL_LEN")
    if args.seq_length != args.vllm_max_model_len:
        raise ValueError("Training and rollout sequence limits differ")
    return args


def check_config(argv):
    args = parse_config(argv)
    import vime

    if Path(vime.__file__).resolve().parent != ROOT / "vime":
        raise ValueError("vime import does not resolve to this checkout")
    policy = read_json(Path(args.hf_checkpoint) / "config.json")
    text = policy.get("text_config", policy)
    expected = {
        "hidden_size": 2048,
        "vocab_size": 248320,
        "num_hidden_layers": 40,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "num_experts": 256,
    }
    for key, value in expected.items():
        if text.get(key) != value:
            raise ValueError(f"Policy config mismatch: {key}={text.get(key)}, expected {value}")
    validate_dspark_args(args)
    if args.dspark_block_size != 8 or args.dspark_target_layer_ids != (1, 9, 19, 29, 36):
        raise ValueError("Draft block size / feature layers differ from the migration baseline")
    draft_dir = Path(args.dspark_pretrained_model).resolve().parent
    if Path(args.vllm_speculative_config["model"]).resolve() != draft_dir:
        raise ValueError("Inference and training draft paths differ")
    with Path(args.dspark_pretrained_model).open("rb") as file:
        length = struct.unpack("<Q", file.read(8))[0]
        if length > 16 * 1024 * 1024:
            raise ValueError("Invalid safetensors header length")
        header = json.loads(file.read(length))
    data_bytes = Path(args.dspark_pretrained_model).stat().st_size - 8 - length
    for name, tensor in header.items():
        if name == "__metadata__":
            continue
        start, end = tensor["data_offsets"]
        if not 0 <= start <= end <= data_bytes:
            raise ValueError(f"Truncated or invalid safetensors payload: {name}")
    for name in ("embed_tokens.weight", "lm_head.weight"):
        if header.get(name, {}).get("shape") != [248320, 2048]:
            raise ValueError(f"Draft tensor shape mismatch: {name}")
    load = Path(args.load).resolve()
    marker = (load / "latest_checkpointed_iteration.txt").read_text().strip()
    if marker != "release" and not marker.isdecimal():
        raise ValueError("Invalid checkpoint iteration marker")
    checkpoint = load / ("release" if marker == "release" else f"iter_{int(marker):07d}")
    metadata = read_json(checkpoint / "metadata.json")
    if metadata.get("sharded_backend") != "torch_dist" or not (checkpoint / ".metadata").is_file():
        raise ValueError("A complete torch_dist checkpoint directory is required")
    if not args.finetune and marker == "release":
        raise ValueError("RESUME_FROM must be an iteration checkpoint, not a policy release")
    save = Path(args.save).resolve()
    for protected in (Path(args.hf_checkpoint).resolve(), draft_dir, load, Path(args.prompt_data).resolve()):
        if save == protected or save in protected.parents or protected in save.parents:
            raise ValueError(f"SAVE_DIR overlaps input data/checkpoint: {protected}")
    records = 0
    with Path(args.prompt_data).open() as file:
        for number, line in enumerate(file, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            if not record.get("prompt") or "label" not in record:
                raise ValueError(f"Dataset line {number} requires nonempty prompt and label")
            records += 1
    if records < args.rollout_batch_size:
        raise ValueError("Dataset has fewer records than ROLLOUT_BATCH_SIZE")
    print(f"[config] checkout={ROOT}; policy=Qwen3.6-35B-A3B; draft block=8, layers=5, hooks=1/9/19/29/36")
    print(f"[config] TP1/PP1/CP1/EP8, rollout TP8; freeze_policy={args.dspark_freeze_policy}; data={records}")
    print(f'[config] load={checkpoint}; mode={"finetune" if args.finetune else "resume"}; save={save}')
    print("[config] PASS (configuration only; no model load, NPU allocation or Ray connection)")
    return args


def check_dependencies():
    errors = []
    for name in ("torch_npu", "ray", "megatron.core", "mindspeed", "vllm", "vllm_ascend"):
        try:
            spec = importlib.util.find_spec(name)
            if spec is None:
                raise ImportError("not installed")
            print(f"[dependency] {name}: {spec.origin}")
        except Exception as exc:
            errors.append(f"{name}: {exc}")
    try:
        from pydantic import TypeAdapter
        from vllm.config.speculative import SpeculativeMethod

        TypeAdapter(SpeculativeMethod).validate_python("dspark")
    except Exception:
        errors.append("D1: installed vLLM SpeculativeMethod does not accept dspark (or config import failed)")
    try:
        from vllm.model_executor.models import ModelRegistry

        if "Qwen3DSparkModel" not in ModelRegistry.get_supported_archs():
            raise ValueError("Qwen3DSparkModel not registered")
        module = importlib.import_module("vllm.model_executor.models.qwen3_dspark")
        if not callable(getattr(module.Qwen3DSparkForCausalLM, "load_weights", None)):
            raise ValueError("draft loader missing")
    except Exception as exc:
        errors.append(f"D1: draft registry/model/loader unavailable: {exc}")
    try:
        # Match worker startup: register ops before importing attention/proposers.
        importlib.import_module("vllm_ascend.ops")
        importlib.import_module("vllm_ascend.spec_decode.dspark_proposer")
        importlib.import_module("vllm_ascend.patch.worker.patch_qwen3_dspark")
    except Exception as exc:
        errors.append(f"D2: Ascend DSpark proposer/patch imports failed: {exc}")
    if errors:
        raise ValueError("\n".join(errors))
    print("[dependency] PASS imports/registration; server hot reload and NPU execution remain runtime checks")


def runtime_env():
    names = (
        "PYTHONPATH",
        "ASCEND_RT_VISIBLE_DEVICES",
        "RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES",
        "SLIME_SCRIPT_TRAIN_BACKEND",
        "PYTHONUNBUFFERED",
        "VLLM_VERSION",
        "VLLM_USE_V2_MODEL_RUNNER",
        "DSPARK_RUNTIME",
        "VLLM_ASCEND_ENABLE_NZ",
        "QWEN36_CAUSAL_CONV1D_IMPL",
        "PYTORCH_NPU_ALLOC_CONF",
        "HCCL_HOST_SOCKET_PORT_RANGE",
        "HCCL_NPU_SOCKET_PORT_RANGE",
        "HCCL_CONNECT_TIMEOUT",
        "HCCL_EXEC_TIMEOUT",
        "HCCL_BUFFSIZE",
        "DISABLE_L2_CACHE",
        "WANDB_MODE",
        "HF_HUB_OFFLINE",
        "TRANSFORMERS_OFFLINE",
        "NO_PROXY",
        "no_proxy",
    )
    env = {name: os.environ[name] for name in names if name in os.environ}
    for name in ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        env[name] = ""
    return {"env_vars": env}


def parse_training_args(argv):
    sys.argv = [str(ROOT / "train.py"), *argv]
    # Register MindSpeed flags before Megatron's ignore_unknown_args parser can
    # discard them (notably optimization-level=0 used by this model spec).
    importlib.import_module("torch_npu")
    importlib.import_module("mindspeed.megatron_adaptor")
    driver = importlib.import_module("train")

    parsed = driver.parse_args()
    if getattr(parsed, "optimization_level", None) != 0:
        raise ValueError("MindSpeed must parse optimization-level=0 for this launch")
    return driver, parsed


def main():
    mode = sys.argv[1]
    argv = sys.argv[3:]
    if sys.argv[2] != "--" or mode not in (
        "--config-only",
        "--print-command",
        "--preflight",
        "--cpu-preflight",
        "--run",
    ):
        raise ValueError("Use run-qwen36-35B-A3B-dspark-colocate-npu.sh")
    if mode == "--print-command":
        parse_config(argv)
        print(shlex.join([sys.executable, str(ROOT / "train.py"), *argv]))
        return
    args = check_config(argv)
    if mode == "--config-only":
        return
    if mode == "--cpu-preflight":
        from examples.dspark.cpu_guard import no_accelerators

        with no_accelerators():
            check_dependencies()
            from vllm.transformers_utils.configs.speculators import SpeculatorsConfig

            config = SpeculatorsConfig.from_pretrained(args.vllm_speculative_config["model"])
            if (
                config.architectures != ["Qwen3DSparkModel"]
                or tuple(config.target_layer_ids) != args.dspark_target_layer_ids
            ):
                raise ValueError("Inference architecture / feature hooks differ from training")
            if config.block_size != args.dspark_block_size or config.mask_token_id != args.dspark_mask_token_id:
                raise ValueError("Inference block / mask differs from training")
            parse_training_args(argv)
            print("[cpu-preflight] PASS config conversion, imports and production parser; no accelerator/Ray startup")
        return
    check_dependencies()
    # Parse through the same imports/validators as the real driver, before Ray init.
    driver, parsed = parse_training_args(argv)
    print("[arguments] PASS production argument parser with MindSpeed")
    if mode == "--preflight":
        return
    import ray

    ray.init(address=os.environ["RAY_ADDRESS"], runtime_env=runtime_env())
    try:
        nodes = [n for n in ray.nodes() if n.get("Alive") and n.get("Resources", {}).get("NPU", 0) > 0]
        if len(nodes) != 1 or nodes[0]["Resources"].get("NPU") != 8:
            raise ValueError("Use a dedicated single-node Ray head advertising exactly eight NPU resources")
        if nodes[0]["NodeManagerAddress"] != ray.util.get_node_ip_address():
            raise ValueError("This example requires the Ray NPU node and driver on the same host")
        if ray.available_resources().get("NPU", 0) < 8:
            raise ValueError("Ray head does not currently have eight available NPU resources")
        output = Path(args.save)
        output.mkdir(parents=True, exist_ok=True)
        (output / "dspark-launch.json").write_text(
            json.dumps(
                {"checkout": str(ROOT), "python": sys.executable, "argv": argv, "runtime_env": runtime_env()},
                indent=2,
                ensure_ascii=False,
            )
            + "\n"
        )
        driver.train(parsed)
    finally:
        ray.shutdown()  # Disconnect this driver; do not stop the shared head or other processes.


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError) as exc:
        print(f"[DSpark FAIL] {exc}", file=sys.stderr)
        sys.exit(2)

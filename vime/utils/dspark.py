"""DSpark argument/config validation without importing Megatron or accelerator runtimes."""

import json
import math
from pathlib import Path


_MODEL_DEFAULTS = {
    "block_size": 7,
    "num_draft_layers": 5,
    "target_layer_ids": (1, 9, 17, 25, 33),
    "mask_token_id": 151669,
    "markov_rank": 256,
    "markov_head_type": "vanilla",
    "intermediate_size": 0,
    "rotary_base": 10000.0,
}


def add_dspark_arguments(parser):
    group = parser.add_argument_group("DSpark online training")
    group.add_argument(
        "--dspark-pretrained-model",
        help="Local draft .safetensors file; adjacent config.json supplies model dimensions.",
    )
    for name in _MODEL_DEFAULTS:
        kwargs = {"default": None}
        if name == "target_layer_ids":
            kwargs.update(
                type=int, nargs="+", help="Zero-based policy decoder OUTPUT layer indices (no embedding index)."
            )
        elif name == "markov_head_type":
            kwargs.update(choices=("vanilla", "gated", "rnn"))
        else:
            kwargs["type"] = float if name == "rotary_base" else int
        group.add_argument("--dspark-" + name.replace("_", "-"), **kwargs)
    group.add_argument("--dspark-num-anchors", type=int, default=512)
    for name, default in (
        ("ce-loss-alpha", 0.1),
        ("l1-loss-alpha", 0.9),
        ("confidence-head-alpha", 1.0),
        ("loss-decay-gamma", 4.0),
        ("draft-loss-weight", 1.0),
    ):
        group.add_argument("--dspark-" + name, type=float, default=default)
    group.add_argument("--dspark-disable-confidence-head", action="store_true")
    group.add_argument("--dspark-freeze-policy", action="store_true")
    return parser


def validate_dspark_args(args):
    """Enable only for method=dspark; resolve local metadata and fail on incompatible combinations.

    The first migration target is TP=PP=CP=1, with expert parallelism allowed.
    Wiring the model into the training loop is a separate migration step.
    """
    speculative = getattr(args, "vllm_speculative_config", None) or {}
    if isinstance(speculative, str):
        speculative = json.loads(speculative)
    args.dspark_enabled = isinstance(speculative, dict) and speculative.get("method") == "dspark"
    if not args.dspark_enabled:
        return
    if getattr(args, "train_backend", "megatron") != "megatron":
        raise ValueError("DSpark online training requires the megatron backend")
    for name in (
        "tensor_model_parallel_size",
        "pipeline_model_parallel_size",
        "context_parallel_size",
        "virtual_pipeline_model_parallel_size",
    ):
        if getattr(args, name, 1) not in (None, 1):
            raise ValueError(f"DSpark currently requires {name}=1")
    for name in ("enable_mtp_training", "overlap_moe_expert_parallel_comm"):
        if getattr(args, name, False):
            raise ValueError(f"DSpark does not yet support {name}")

    if getattr(args, "calculate_per_token_loss", False):
        raise ValueError("DSpark currently requires calculate_per_token_loss=False")
    if getattr(args, "only_train_params_name_list", None) or getattr(args, "freeze_params_name_list", None):
        raise ValueError("DSpark uses --dspark-freeze-policy; parameter-name freeze filters are not supported")
    if getattr(args, "mtp_num_layers", None):
        raise ValueError("DSpark currently requires a policy without MTP layers")
    if getattr(args, "fp8", None) or getattr(args, "fp8_param_gather", False):
        raise ValueError("DSpark training currently supports FP32/BF16 policy weights, not FP8")

    if getattr(args, "ckpt_format", "torch_dist") != "torch_dist":
        raise ValueError("DSpark training checkpoints currently require --ckpt-format torch_dist")

    if getattr(args, "megatron_to_hf_mode", "raw") != "raw":
        raise ValueError("DSpark weight synchronization currently requires --megatron-to-hf-mode raw")

    metadata = {}
    draft = {}
    checkpoint_path = getattr(args, "dspark_pretrained_model", None)
    if checkpoint_path:
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.is_file() or checkpoint_path.suffix != ".safetensors":
            raise ValueError("--dspark-pretrained-model must be a local .safetensors file")
        config_path = checkpoint_path.parent / "config.json"
        if not config_path.is_file():
            raise ValueError("DSpark pretrained weights require an adjacent config.json")
        draft = json.loads(config_path.read_text())
        metadata = draft.get("transformer_layer_config", draft)
        required = (
            "hidden_size",
            "vocab_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "intermediate_size",
        )
        if any(not isinstance(metadata.get(key), int) or metadata[key] <= 0 for key in required):
            raise ValueError("DSpark checkpoint config requires positive model dimensions: " + ", ".join(required))
        if draft.get("sample_from_anchor", True) is not True:
            raise ValueError("DSpark currently requires sample_from_anchor=true")
        if draft.get("sliding_window_non_causal", False) or metadata.get("sliding_window"):
            raise ValueError("DSpark sliding-window attention is not supported")
        rope = metadata.get("rope_parameters") or metadata.get("rope_scaling") or {}
        if (
            rope.get("rope_type", rope.get("type", "default")) != "default"
            or rope.get("partial_rotary_factor", 1.0) != 1.0
        ):
            raise ValueError("DSpark draft requires full, default RoPE (independent of policy RoPE)")
        if metadata.get("partial_rotary_factor", 1.0) != 1.0:
            raise ValueError("DSpark draft requires full RoPE")
        if any(t != "full_attention" for t in metadata.get("layer_types", [])):
            raise ValueError("DSpark draft layers must use full_attention")
        if (
            metadata.get("attention_bias", False)
            or metadata.get("mlp_bias", False)
            or metadata.get("hidden_act", "silu") != "silu"
        ):
            raise ValueError("DSpark requires bias-free attention/MLP and silu activation")
        checkpoint_values = {
            "block_size": draft.get("block_size"),
            "num_draft_layers": metadata.get("num_hidden_layers"),
            "mask_token_id": draft.get("mask_token_id"),
            "markov_rank": draft.get("markov_rank"),
            "markov_head_type": draft.get("markov_head_type"),
            "intermediate_size": metadata.get("intermediate_size"),
            "rotary_base": rope.get("rope_theta", metadata.get("rope_theta")),
        }
        # HF hidden_states[0] is the embedding; capture hooks index decoder outputs from zero.
        if "aux_hidden_state_layer_ids" in draft:
            checkpoint_values["target_layer_ids"] = tuple(i - 1 for i in draft["aux_hidden_state_layer_ids"])
        elif "target_layer_ids" in draft:
            checkpoint_values["target_layer_ids"] = tuple(draft["target_layer_ids"])
        for name, value in checkpoint_values.items():
            explicit = getattr(args, "dspark_" + name, None)
            if name == "target_layer_ids" and explicit is not None:
                explicit = tuple(explicit)
            if value is not None:
                if explicit is not None and explicit != value:
                    raise ValueError(f"dspark_{name}={explicit} conflicts with checkpoint value {value}")
                setattr(args, "dspark_" + name, value)
        for name in ("hidden_size", "vocab_size"):
            policy_value = getattr(args, name, None)
            if policy_value and metadata.get(name) and policy_value != metadata[name]:
                raise ValueError(f"DSpark checkpoint {name}={metadata[name]} differs from policy {policy_value}")
        if draft.get("draft_vocab_size", metadata.get("vocab_size")) != metadata.get("vocab_size"):
            raise ValueError("DSpark reduced draft vocabulary is not supported")
        if not draft.get("enable_confidence_head", True):
            args.dspark_disable_confidence_head = True

    args.dspark_model_config = metadata
    args.dspark_confidence_head_with_markov = draft.get("confidence_head_with_markov", True)
    for name, default in _MODEL_DEFAULTS.items():
        if getattr(args, "dspark_" + name, None) is None:
            setattr(args, "dspark_" + name, default)
    args.dspark_target_layer_ids = tuple(args.dspark_target_layer_ids)
    for name in ("block_size", "num_draft_layers", "num_anchors"):
        if getattr(args, "dspark_" + name) <= 0:
            raise ValueError(f"dspark_{name} must be positive")
    if args.dspark_markov_rank < 0 or args.dspark_intermediate_size < 0:
        raise ValueError("DSpark markov rank/intermediate size must be nonnegative")
    if args.dspark_markov_head_type not in ("vanilla", "gated", "rnn"):
        raise ValueError("Unsupported DSpark Markov head type")
    if (
        not args.dspark_disable_confidence_head
        and args.dspark_confidence_head_with_markov
        and args.dspark_markov_rank == 0
    ):
        raise ValueError("DSpark confidence head with Markov features requires markov_rank > 0")
    layers = args.dspark_target_layer_ids
    if not layers or tuple(sorted(set(layers))) != layers or layers[0] < 0:
        raise ValueError("DSpark target layer IDs must be nonnegative and strictly increasing")
    if getattr(args, "num_layers", None) and layers[-1] >= args.num_layers:
        raise ValueError("DSpark target layer ID exceeds policy num_layers")
    vocab = metadata.get("vocab_size") or getattr(args, "vocab_size", None)
    if args.dspark_mask_token_id < 0 or (vocab and args.dspark_mask_token_id >= vocab):
        raise ValueError("DSpark mask token ID is outside the policy vocabulary")
    for name in (
        "ce_loss_alpha",
        "l1_loss_alpha",
        "confidence_head_alpha",
        "draft_loss_weight",
        "loss_decay_gamma",
        "rotary_base",
    ):
        value = getattr(args, "dspark_" + name)
        if not math.isfinite(value) or value < 0 or (name == "rotary_base" and value == 0):
            raise ValueError(f"Invalid dspark_{name}: {value}")
    if (
        args.dspark_draft_loss_weight == 0
        or (
            args.dspark_ce_loss_alpha
            + args.dspark_l1_loss_alpha
            + (0 if args.dspark_disable_confidence_head else args.dspark_confidence_head_alpha)
        )
        == 0
    ):
        raise ValueError("DSpark requires a positive effective loss weight")
    heads = metadata.get("num_attention_heads")
    kv_heads = metadata.get("num_key_value_heads")
    head_dim = metadata.get("head_dim")
    if heads is not None and kv_heads is not None and (heads <= 0 or kv_heads <= 0 or heads % kv_heads):
        raise ValueError("DSpark attention heads must be divisible by positive KV heads")
    if head_dim is not None and (head_dim <= 0 or head_dim % 2):
        raise ValueError("DSpark head_dim must be positive and even")
    if speculative.get("num_speculative_tokens", args.dspark_block_size) != args.dspark_block_size:
        raise ValueError("DSpark block size must match vllm num_speculative_tokens")

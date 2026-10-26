"""Configuration coverage without GPU, Megatron, or real model allocations."""

import argparse
import json
from types import SimpleNamespace

import pytest

from vime.utils.dspark import add_dspark_arguments, validate_dspark_args

NUM_GPUS = 0
pytestmark = pytest.mark.unit


def make_args(*flags, **overrides):
    args = add_dspark_arguments(argparse.ArgumentParser()).parse_args(flags)
    vars(args).update(
        train_backend="megatron",
        vllm_speculative_config={"method": "dspark", "num_speculative_tokens": 8},
        num_layers=40,
        hidden_size=2048,
        vocab_size=248320,
        padded_vocab_size=248320,
    )
    vars(args).update(overrides)
    return args


@pytest.fixture
def checkpoint(tmp_path):
    config = {
        "block_size": 8,
        "mask_token_id": 248077,
        "markov_rank": 256,
        "markov_head_type": "vanilla",
        "aux_hidden_state_layer_ids": [2, 10, 20, 30, 37],
        "draft_vocab_size": 248320,
        "transformer_layer_config": {
            "hidden_size": 2048,
            "vocab_size": 248320,
            "num_hidden_layers": 5,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "intermediate_size": 6144,
            "rope_parameters": {"rope_theta": 10000000, "rope_type": "default"},
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    weights = tmp_path / "model.safetensors"
    weights.touch()  # Argument validation reads metadata only.
    return weights


@pytest.mark.parametrize("speculative", [None, {}, {"method": "mtp"}, {"method": "eagle3"}])
def test_disabled_does_not_read_checkpoint_or_reject_existing_modes(speculative):
    args = make_args(
        "--dspark-pretrained-model",
        "/nonexistent/model.safetensors",
        vllm_speculative_config=speculative,
        tensor_model_parallel_size=8,
        enable_mtp_training=True,
    )
    before = vars(args).copy()
    validate_dspark_args(args)
    assert vars(args) == {**before, "dspark_enabled": False}


def test_qwen36_metadata_and_separate_draft_dimensions(checkpoint):
    from vime.backends.megatron_utils.dspark.modeling import build_dspark_config

    args = make_args("--dspark-pretrained-model", str(checkpoint))
    validate_dspark_args(args)
    assert args.dspark_enabled
    assert args.dspark_target_layer_ids == (1, 9, 19, 29, 36)
    policy = SimpleNamespace(
        hidden_size=2048,
        num_attention_heads=16,
        num_query_groups=2,
        kv_channels=256,
        rotary_base=10000,
        ffn_hidden_size=512,
    )
    config = build_dspark_config(args, policy)
    assert (config.block_size, config.intermediate_size, config.rotary_base, config.mask_token_id) == (
        8,
        6144,
        10000000,
        248077,
    )
    assert (config.num_attention_heads, config.num_key_value_heads, config.head_dim) == (16, 2, 256)


@pytest.mark.parametrize(
    "field,value",
    [
        ("tensor_model_parallel_size", 2),
        ("pipeline_model_parallel_size", 2),
        ("context_parallel_size", 2),
        ("virtual_pipeline_model_parallel_size", 2),
        ("enable_mtp_training", True),
        ("train_backend", "fsdp"),
        ("overlap_moe_expert_parallel_comm", True),
        ("hidden_size", 4096),
        ("vocab_size", 32000),
    ],
)
def test_incompatible_policy_rejected(checkpoint, field, value):
    args = make_args("--dspark-pretrained-model", str(checkpoint), **{field: value})
    with pytest.raises(ValueError):
        validate_dspark_args(args)


@pytest.mark.parametrize(
    "flag,value",
    [
        ("block-size", "7"),
        ("mask-token-id", "151669"),
        ("intermediate-size", "9728"),
        ("rotary-base", "10000"),
        ("num-anchors", "0"),
        ("ce-loss-alpha", "nan"),
        ("draft-loss-weight", "0"),
    ],
)
def test_bad_cli_values_rejected(checkpoint, flag, value):
    args = make_args("--dspark-pretrained-model", str(checkpoint), "--dspark-" + flag, value)
    with pytest.raises(ValueError):
        validate_dspark_args(args)


def test_unsupported_draft_rope_rejected(checkpoint):
    path = checkpoint.parent / "config.json"
    config = json.loads(path.read_text())
    config["transformer_layer_config"]["rope_parameters"]["rope_type"] = "yarn"
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="RoPE"):
        validate_dspark_args(make_args("--dspark-pretrained-model", str(checkpoint)))


def test_defaults_without_checkpoint_and_explicit_overrides():
    args = make_args(vllm_speculative_config={"method": "dspark"}, vocab_size=151936)
    validate_dspark_args(args)
    assert (args.dspark_block_size, args.dspark_mask_token_id) == (7, 151669)
    args = make_args(
        "--dspark-block-size",
        "8",
        "--dspark-mask-token-id",
        "248077",
        "--dspark-target-layer-ids",
        "1",
        "9",
        "19",
        "29",
        "36",
    )
    validate_dspark_args(args)
    assert args.dspark_target_layer_ids == (1, 9, 19, 29, 36)


def test_speculative_block_mismatch(checkpoint):
    args = make_args(
        "--dspark-pretrained-model",
        str(checkpoint),
        vllm_speculative_config={"method": "dspark", "num_speculative_tokens": 7},
    )
    with pytest.raises(ValueError, match="num_speculative_tokens"):
        validate_dspark_args(args)


@pytest.mark.parametrize("enabled", [False, True])
def test_real_argument_provider_and_yaml_validation_order(checkpoint, monkeypatch, enabled):
    import importlib.util
    import sys
    import types
    from pathlib import Path

    router = types.ModuleType("vllm_router.launch_router")
    router.RouterArgs = SimpleNamespace(add_cli_args=lambda parser, **kwargs: parser)
    vllm_arguments = types.ModuleType("vime.backends.vllm_utils.arguments")
    vllm_arguments.validate_args = lambda args: args
    vllm_arguments.vllm_parse_args = lambda args: args
    logging_utils = types.ModuleType("vime.utils.logging_utils")
    logging_utils.configure_logger = lambda *args, **kwargs: None
    for name, module in (
        ("vllm_router.launch_router", router),
        ("vime.backends.vllm_utils.arguments", vllm_arguments),
        ("vime.utils.logging_utils", logging_utils),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    path = Path(__file__).resolve().parents[1] / "vime/utils/arguments.py"
    spec = importlib.util.spec_from_file_location("dspark_argument_entrypoint_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    parser = module.get_vime_extra_args_provider()(argparse.ArgumentParser())
    args = parser.parse_args(
        ["--num-rollout", "1", "--rollout-batch-size", "4", "--dspark-pretrained-model", str(checkpoint)]
    )
    vars(args).update(
        load=None,
        ref_load=None,
        save=None,
        save_interval=None,
        global_batch_size=8,
        micro_batch_size=1,
        debug_train_only=False,
        debug_rollout_only=False,
        load_debug_rollout_data=None,
        use_dynamic_batch_size=False,
        eps_clip=0.2,
        train_backend="megatron",
        qkv_format="thd",
        num_layers=40,
        hidden_size=2048,
        vocab_size=248320,
    )
    monkeypatch.delenv("RESOURCE_LAYOUT", raising=False)
    module.vime_validate_args(args)
    assert args.dspark_enabled is False
    # A custom YAML override is resolved before DSpark validation, including method activation.
    args = parser.parse_args(
        ["--num-rollout", "1", "--rollout-batch-size", "4", "--dspark-pretrained-model", str(checkpoint)]
    )
    vars(args).update(
        load=None,
        ref_load=None,
        save=None,
        save_interval=None,
        global_batch_size=8,
        micro_batch_size=1,
        debug_train_only=False,
        debug_rollout_only=False,
        load_debug_rollout_data=None,
        use_dynamic_batch_size=False,
        eps_clip=0.2,
        train_backend="megatron",
        qkv_format="thd",
        num_layers=40,
        hidden_size=2048,
        vocab_size=248320,
    )
    yaml_path = checkpoint.parent / "custom.yaml"
    yaml_path.write_text(
        "vllm_speculative_config:\n  method: " + ("dspark" if enabled else "mtp") + "\n  num_speculative_tokens: 8\n"
    )
    args.custom_config_path = str(yaml_path)
    module.vime_validate_args(args)
    assert args.dspark_enabled is enabled
    if enabled:
        assert args.dspark_target_layer_ids == (1, 9, 19, 29, 36)

"""Opt-in tests against the patched inference sources, with CPU tensors only.

Hardware attention is replaced by an inert holder; all model parameters, packed
loaders, TP slicing and fused KV rebuilding are real. This does not validate NPU
kernels, collectives, inference output or memory/offload behaviour.
"""

import os
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

NUM_GPUS = 0
pytestmark = pytest.mark.skipif(os.environ.get("DSPARK_RUNTIME_TESTS") != "1", reason="requires pinned DSpark runtime")


@pytest.fixture(scope="module", autouse=True)
def cpu_only():
    from examples.dspark.cpu_guard import no_accelerators

    with no_accelerators():
        yield


def build_model(tp, rank):
    import vllm.distributed.parallel_state as ps
    import vllm.model_executor.models.qwen3_dflash as dflash
    from transformers import Qwen3Config
    from vllm.config import CompilationConfig, CompilationMode, VllmConfig, set_current_vllm_config
    from vllm.model_executor.models.qwen3_dspark import Qwen3DSparkForCausalLM

    class CPUAttention(torch.nn.Module):
        def __init__(self, *args, prefix, **kwargs):
            super().__init__()
            self.layer_name = prefix

    hf = Qwen3Config(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=2,
        vocab_size=64,
        max_position_embeddings=32,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
    )
    hf.markov_rank = 4
    hf.enable_confidence_head = True
    hf.confidence_head_with_markov = True
    hf.dflash_config = {"target_layer_ids": [0, 2]}
    config = VllmConfig()
    config.compilation_config = CompilationConfig(mode=CompilationMode.NONE, custom_ops=["none"])
    config.model_config = SimpleNamespace(dtype=torch.float32, get_num_layers=lambda _: 4, get_vocab_size=lambda: 64)
    config.speculative_config = SimpleNamespace(draft_model_config=SimpleNamespace(hf_config=hf, quantization=None))
    with ExitStack() as stack:
        stack.enter_context(patch.object(ps, "_TP", SimpleNamespace(rank_in_group=rank, world_size=tp)))
        stack.enter_context(patch.object(dflash, "Attention", CPUAttention))
        stack.enter_context(set_current_vllm_config(config))
        stack.enter_context(torch.device("cpu"))
        return Qwen3DSparkForCausalLM(vllm_config=config)


def training_weights():
    from vime.backends.megatron_utils.dspark.common import DSparkConfig
    from vime.backends.megatron_utils.dspark.export import export_dspark_model_weights
    from vime.backends.megatron_utils.dspark.modeling import DSparkModel

    config = DSparkConfig(
        hidden_size=16,
        vocab_size=64,
        org_vocab_size=64,
        num_draft_layers=2,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=2,
        intermediate_size=32,
        target_layer_ids=(0, 2),
        markov_rank=4,
        enable_confidence_head=True,
        confidence_head_with_markov=True,
        mask_token_id=63,
    )
    policy = torch.nn.Module()
    policy.draft_model = DSparkModel(config)
    weights = export_dspark_model_weights([policy], use_policy_embedding=False)
    # Deterministic distinct rows catch wrong TP offsets/replication.
    return {name: torch.arange(p.numel(), dtype=p.dtype).reshape(p.shape) / 1000 for name, p in weights}


def expected_parameter(name, weights, tp, rank):
    key = name.removeprefix("model.")
    if "qkv_proj" in key:
        q, k, v = [weights[key.replace("qkv_proj", part)] for part in ("q_proj", "k_proj", "v_proj")]
        if tp > 1:
            q = q.chunk(tp, dim=0)[rank]
            k, v = k.chunk(2, dim=0)[rank // 4], v.chunk(2, dim=0)[rank // 4]
        return torch.cat([q, k, v])
    if "gate_up_proj" in key:
        return torch.cat(
            [weights[key.replace("gate_up_proj", part)].chunk(tp, dim=0)[rank] for part in ("gate_proj", "up_proj")]
        )
    value = weights[key]
    if key in (
        "embed_tokens.weight",
        "lm_head.weight",
        "markov_head.markov_w1.weight",
        "markov_head.markov_w2.weight",
    ):
        return value.chunk(tp, dim=0)[rank]
    if key.endswith(("o_proj.weight", "down_proj.weight")):
        return value.chunk(tp, dim=1)[rank]
    return value


@pytest.mark.parametrize("tp,rank", [(1, 0), *[(8, rank) for rank in range(8)]])
def test_real_loader_full_checkpoint_and_two_bucket_updates(tp, rank):
    model = build_model(tp, rank)
    weights = training_weights()
    assert model.load_weights(weights.items()) == set(dict(model.named_parameters()))
    assert model.has_own_embed_tokens and model.has_own_lm_head
    for iteration in range(3):
        if iteration:
            weights = {name: value + 0.25 for name, value in weights.items()}
            for name, value in weights.items():
                # Every single-tensor bucket, including confidence, must be written.
                assert model.load_weights([(name, value)])
        for name, parameter in model.named_parameters():
            assert parameter.device.type == "cpu"
            torch.testing.assert_close(parameter, expected_parameter(name, weights, tp, rank), rtol=0, atol=0)
        expected_kv = torch.cat(
            [layer.self_attn.qkv_proj.weight[layer.self_attn.q_size :] for layer in model.model.layers]
        )
        torch.testing.assert_close(model.model._fused_kv_weight, expected_kv, rtol=0, atol=0)
    with pytest.raises((KeyError, ValueError)):
        model.load_weights([("unknown.weight", torch.ones(1))])


def test_speculators_config_and_registry():
    from pydantic import TypeAdapter
    from vllm.config.speculative import SpeculativeMethod
    from vllm.model_executor.models import ModelRegistry
    from vllm.transformers_utils.configs.speculators import SpeculatorsConfig

    TypeAdapter(SpeculativeMethod).validate_python("dspark")
    data = {
        "speculators_model_type": "dspark",
        "transformer_layer_config": {},
        "aux_hidden_state_layer_ids": [2, 10, 20, 30, 37],
        "block_size": 8,
        "mask_token_id": 248077,
        "markov_rank": 256,
        "markov_head_type": "vanilla",
    }
    result = SpeculatorsConfig.extract_transformers_pre_trained_config(data)
    assert result["architectures"] == ["Qwen3DSparkModel"]
    assert result["target_layer_ids"] == [1, 9, 19, 29, 36]
    assert result["dflash_config"]["target_layer_ids"] == result["target_layer_ids"]
    assert result["markov_rank"] == 256 and result["mask_token_id"] == 248077
    assert "Qwen3DSparkModel" in ModelRegistry.get_supported_archs()


def test_ascend_keeps_equal_but_independent_draft_parameters():
    import vllm_ascend.ops  # noqa: F401
    from vllm.model_executor.models.qwen3_dspark import Qwen3DSparkForCausalLM
    from vllm_ascend.spec_decode import llm_base_proposer

    assert llm_base_proposer.Qwen3DSparkForCausalLM is Qwen3DSparkForCausalLM
    cls = llm_base_proposer.AscendSpecDecodeBaseProposer
    draft = SimpleNamespace(has_own_embed_tokens=True, has_own_lm_head=True)
    draft.model = SimpleNamespace(embed_tokens=torch.nn.Embedding(64, 16))
    draft.lm_head = torch.nn.Linear(16, 64, bias=False)
    target = SimpleNamespace(
        model=SimpleNamespace(embed_tokens=torch.nn.Embedding(64, 16)), lm_head=torch.nn.Linear(16, 64, bias=False)
    )
    target.model.embed_tokens.load_state_dict(draft.model.embed_tokens.state_dict())
    target.lm_head.load_state_dict(draft.lm_head.state_dict())
    proposer = SimpleNamespace(method="dspark", model=draft)
    cls._maybe_share_embeddings(proposer, target)
    cls._maybe_share_lm_head(proposer, target)
    assert draft.model.embed_tokens.weight.data_ptr() != target.model.embed_tokens.weight.data_ptr()
    assert draft.lm_head.weight.data_ptr() != target.lm_head.weight.data_ptr()
    original = target.model.embed_tokens.weight.detach().clone()
    with torch.no_grad():
        draft.model.embed_tokens.weight.add_(1)
    torch.testing.assert_close(target.model.embed_tokens.weight, original)
    for attr, method in (
        ("has_own_embed_tokens", cls._maybe_share_embeddings),
        ("has_own_lm_head", cls._maybe_share_lm_head),
    ):
        setattr(draft, attr, False)
        with pytest.raises(ValueError, match="requires its own"):
            method(proposer, target)
        setattr(draft, attr, True)


def test_real_speculative_config_selects_parallel_dspark(tmp_path):
    import json

    from vllm.config import ModelConfig, ParallelConfig, SpeculativeConfig

    target_dir, draft_dir = tmp_path / "target", tmp_path / "draft"
    target_dir.mkdir()
    draft_dir.mkdir()
    transformer = dict(
        model_type="qwen3",
        architectures=["Qwen3ForCausalLM"],
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=4,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=2,
        vocab_size=64,
        max_position_embeddings=32,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
    )
    (target_dir / "config.json").write_text(json.dumps(transformer))
    draft_config = dict(
        speculators_model_type="dspark",
        transformer_layer_config={**transformer, "num_hidden_layers": 2},
        aux_hidden_state_layer_ids=[1, 3],
        block_size=3,
        mask_token_id=63,
        markov_rank=4,
        markov_head_type="vanilla",
        draft_vocab_size=64,
        architectures=["DSparkDraftModel"],
        speculators_config={},
    )
    (draft_dir / "config.json").write_text(json.dumps(draft_config))
    target = ModelConfig(
        model=str(target_dir), skip_tokenizer_init=True, dtype="float32", max_model_len=32, enforce_eager=True
    )
    spec = SpeculativeConfig(
        method="dspark",
        model=str(draft_dir),
        num_speculative_tokens=3,
        target_model_config=target,
        target_parallel_config=ParallelConfig(tensor_parallel_size=8),
    )
    assert spec.use_dspark() and spec.use_eagle() and spec.parallel_drafting
    assert spec.draft_tensor_parallel_size == 8
    assert spec.draft_model_config.architectures == ["Qwen3DSparkModel"]
    assert spec.draft_model_config.hf_config.target_layer_ids == [0, 2]

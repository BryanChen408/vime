"""CPU numerical regressions for the standalone DSpark training core."""

import sys
import types
from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from torch import nn

from vime.backends.megatron_utils.dspark.attention import DSparkParallelAttention, DSparkRotaryEmbedding
from vime.backends.megatron_utils.dspark.common import (
    VOCAB_PARAMETER_NAMES,
    DSparkConfig,
    DSparkForwardOutput,
    build_eval_mask,
    create_dspark_attention_mask,
    sample_anchor_positions,
)
from vime.backends.megatron_utils.dspark.export import export_dspark_model_weights
from vime.backends.megatron_utils.dspark.loss import compute_dspark_loss
from vime.backends.megatron_utils.dspark.markov_head import build_markov_head
from vime.backends.megatron_utils.dspark.modeling import DSparkModel, build_dspark_model

NUM_GPUS = 0
pytestmark = pytest.mark.unit


@pytest.fixture
def config():
    return DSparkConfig(
        block_size=3,
        num_draft_layers=1,
        target_layer_ids=(0, 2),
        mask_token_id=10,
        num_anchors=4,
        markov_rank=4,
        hidden_size=8,
        vocab_size=12,
        org_vocab_size=12,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        intermediate_size=16,
    )


def test_anchor_and_eval_masks_stop_at_gaps():
    mask = torch.tensor([[0, 1, 1, 0, 1, 1], [0, 0, 0, 0, 0, 0]])
    anchors, keep = sample_anchor_positions(seq_len=6, loss_mask=mask, num_anchors=4, device=mask.device)
    assert anchors.tolist() == [[1, 4, 0, 0], [0, 0, 0, 0]]
    assert keep.tolist() == [[True, True, False, False], [False] * 4]
    labels = anchors[..., None] + torch.arange(1, 4)
    evaluated = build_eval_mask(
        seq_len=6, loss_mask=mask, label_indices=labels, safe_label_indices=labels.clamp(max=5), block_keep_mask=keep
    )
    assert evaluated[0].tolist() == [[True, False, False], [True, False, False], [False] * 3, [False] * 3]
    assert not evaluated[1].any()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_mask_prevents_context_and_other_block_leakage(dtype):
    torch.manual_seed(4)
    attention = DSparkParallelAttention(8, 2, 1, 4).to(dtype)
    draft = torch.randn(1, 6, 8).to(dtype)
    target = torch.randn(1, 5, 8).to(dtype)
    mask = create_dspark_attention_mask(
        anchor_positions=torch.tensor([[2, 4, 0]]),
        block_keep_mask=torch.tensor([[True, True, False]]),
        seq_len=5,
        block_size=2,
        device=target.device,
        dtype=dtype,
    )
    assert mask.dtype == torch.bool
    positions = torch.tensor([[0, 1, 2, 3, 4, 2, 3, 4, 5, 0, 1]])
    baseline = attention(draft, target, positions, mask)
    changed_target = target.clone()
    changed_target[:, 2:] += 100
    changed_draft = draft.clone()
    changed_draft[:, 2:] += 100
    result = attention(changed_draft, changed_target, positions, mask)
    torch.testing.assert_close(result[:, :2], baseline[:, :2], rtol=0, atol=0)
    assert torch.isfinite(result).all()
    assert torch.count_nonzero(result[:, 4:]) == 0


def test_rope_keeps_fp32_phase_after_bfloat16_conversion():
    rope = DSparkRotaryEmbedding(8, 10000000).to(torch.bfloat16)
    positions = torch.tensor([[1, 12345, 262143]])
    cos, sin = rope(positions)
    frequencies = positions.double()[..., None] / (10000000 ** (torch.arange(0, 8, 2).double() / 8))
    expected = torch.cat([frequencies, frequencies], dim=-1).unsqueeze(1)
    reference_cos, reference_sin = DSparkRotaryEmbedding(8, 10000000)(positions)
    torch.testing.assert_close(cos, reference_cos, rtol=0, atol=0)
    torch.testing.assert_close(sin, reference_sin, rtol=0, atol=0)
    assert cos.dtype == sin.dtype == torch.float32
    torch.testing.assert_close(cos.double(), expected.cos(), rtol=1e-4, atol=3e-4)
    torch.testing.assert_close(sin.double(), expected.sin(), rtol=1e-4, atol=3e-4)


@pytest.mark.parametrize("kind", ["vanilla", "gated", "rnn"])
def test_markov_block_matches_sequential_reference(config, kind):
    torch.manual_seed(6)
    head = build_markov_head(replace(config, markov_head_type=kind))
    base = torch.randn(2, 2, 3, 12, requires_grad=True)
    hidden = torch.randn(2, 2, 3, 8, requires_grad=True)
    tokens = torch.randint(0, 12, (2, 2, 3))
    actual = head.apply_block_logits(base, token_ids=tokens, hidden_states=hidden)
    state = torch.zeros(2, 2, 4)
    expected = []
    for k in range(3):
        embedding = F.embedding(tokens[..., k], head.markov_w1.weight)
        if kind == "gated":
            embedding = (
                embedding
                * F.linear(
                    torch.cat([hidden[..., k, :], embedding], -1), head.gate_proj.weight, head.gate_proj.bias
                ).sigmoid()
            )
        elif kind == "rnn":
            gates, candidate, output = F.linear(
                torch.cat([state, embedding, hidden[..., k, :]], -1), head.joint_proj.weight, head.joint_proj.bias
            ).chunk(3, -1)
            state = gates.sigmoid() * state + (1 - gates.sigmoid()) * candidate.tanh()
            embedding = output.tanh()
        expected.append(base[..., k, :] + F.linear(embedding, head.markov_w2.weight))
    torch.testing.assert_close(actual, torch.stack(expected, -2))
    actual.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters())


def test_three_losses_and_gradients_match_dense_reference(config, monkeypatch):
    import vime.backends.megatron_utils.dspark.loss as loss_module

    monkeypatch.setattr(loss_module, "_L1_VOCAB_CHUNK_SIZE", 5)  # Exercise multiple chunks and recomputation.
    torch.manual_seed(7)
    logits = torch.randn(1, 2, 3, 12, requires_grad=True)
    teacher = torch.randn_like(logits, requires_grad=True)
    confidence = torch.randn(1, 2, 3, requires_grad=True)
    labels = torch.randint(0, 12, (1, 2, 3))
    mask = torch.tensor([[[1, 1, 0], [1, 0, 0]]], dtype=torch.bool)
    outputs = DSparkForwardOutput(logits, labels, mask, mask.any(-1), confidence, teacher)
    actual, metrics = compute_dspark_loss(outputs=outputs, config=config)
    weights = mask * torch.exp(-torch.arange(3) / config.loss_decay_gamma)
    ce = F.cross_entropy(logits.reshape(-1, 12), labels.reshape(-1), reduction="none").view_as(weights)
    l1 = (logits.softmax(-1) - teacher.detach().softmax(-1)).abs().sum(-1)
    bce = F.binary_cross_entropy_with_logits(confidence, (1 - 0.5 * l1).detach(), reduction="none")
    expected = (
        (config.ce_loss_alpha * ce + config.l1_loss_alpha * l1 + config.confidence_head_alpha * bce) * weights
    ).sum() / (weights.sum() + 1e-6)
    torch.testing.assert_close(actual, expected)
    actual_grads = torch.autograd.grad(actual, (logits, confidence), retain_graph=True)
    expected_grads = torch.autograd.grad(expected, (logits, confidence))
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual_grad, expected_grad)
    assert torch.autograd.grad(actual, teacher, allow_unused=True)[0] is None
    assert metrics["dspark/total_loss"] == pytest.approx(expected.item())


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("length,supervised", [(6, True), (6, False), (1, True)])
def test_tiny_draft_backward_and_frozen_weights(config, length, supervised, dtype):
    torch.manual_seed(8)
    model = build_dspark_model(config, nn.Embedding(12, 8), nn.Linear(8, 12, bias=False)).to(dtype)
    hidden = torch.randn(2, length, 16, dtype=dtype, requires_grad=True)
    last_hidden = torch.randn(2, length, 8, dtype=dtype, requires_grad=True)
    output = model(
        torch.randint(0, 12, (2, length)),
        hidden,
        torch.full((2, length), float(supervised)),
        last_hidden,
        target_lm_head_weight=torch.randn(12, 8, dtype=dtype),
    )
    assert output.draft_logits.shape == (2, 4, 3, 12)
    loss, _ = compute_dspark_loss(outputs=output, config=config)
    assert torch.isfinite(loss)
    before = model.fc.weight.detach().clone()
    loss.backward()
    assert model.embed_tokens.weight.grad is model.lm_head.weight.grad is None
    assert hidden.grad is last_hidden.grad is None
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    if supervised and length > 1:
        torch.optim.SGD(model.parameters(), lr=0.1).step()
        assert not torch.equal(before, model.fc.weight)
    else:
        assert loss.item() == 0
        assert torch.count_nonzero(model.fc.weight.grad) == 0


@pytest.mark.parametrize("corruption", ["missing", "shape", "unexpected"])
def test_checkpoint_rejects_invalid_state_before_mutation(config, tmp_path, corruption):
    model = DSparkModel(config)
    state = {name: torch.ones_like(p) for name, p in model.named_parameters()}
    if corruption == "missing":
        state.pop("fc.weight")
    elif corruption == "shape":
        state["fc.weight"] = state["fc.weight"][:1]
    else:
        state["unknown.weight"] = torch.ones(1)
    path = tmp_path / "draft.safetensors"
    save_file(state, path)
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    with pytest.raises(ValueError, match="Incompatible DSpark checkpoint"):
        model.load_pretrained_weights(str(path))
    for name, p in model.named_parameters():
        torch.testing.assert_close(p, before[name], rtol=0, atol=0)


def test_checkpoint_padding_and_export_roundtrip(config, tmp_path, monkeypatch):
    # hidden_size == padded vocabulary catches accidental trimming of non-vocab tensors.
    config = replace(config, hidden_size=12, vocab_size=12, org_vocab_size=11)
    model = DSparkModel(config)
    state = {
        name: p.detach().clone()[:11] if name in VOCAB_PARAMETER_NAMES else p.detach().clone()
        for name, p in model.named_parameters()
    }
    path = tmp_path / "draft.safetensors"
    save_file(state, path)
    model.load_pretrained_weights(str(path))
    for name, p in model.named_parameters():
        if name in VOCAB_PARAMETER_NAMES:
            assert torch.count_nonzero(p[11:]) == 0
    utils = types.ModuleType("megatron.core.utils")
    utils.unwrap_model = lambda model: model
    monkeypatch.setitem(sys.modules, "megatron.core.utils", utils)
    policy = nn.Module()
    policy.draft_model = model
    policy.embedding = nn.Embedding(12, 12)
    exported = dict(export_dspark_model_weights([policy], use_policy_embedding=False))
    assert exported.keys() == state.keys()
    for name in state:
        torch.testing.assert_close(exported[name], state[name])
    policy_export = dict(export_dspark_model_weights([policy], use_policy_embedding=True))
    torch.testing.assert_close(policy_export["embed_tokens.weight"], policy.embedding.weight[:11])


def test_dp_normalization_uses_dp_group_size(config, monkeypatch):
    import vime.backends.megatron_utils.dspark.loss as loss_module

    group = object()
    core = types.ModuleType("megatron.core")
    core.mpu = types.SimpleNamespace(get_data_parallel_group=lambda **kwargs: group)
    monkeypatch.setitem(sys.modules, "megatron.core", core)
    monkeypatch.setattr(loss_module.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(loss_module.dist, "get_world_size", lambda group=None: 2 if group is not None else 8)
    calls = []

    def reduce(tensor, *, op, group):
        calls.append(group)
        tensor.mul_(2)

    monkeypatch.setattr(loss_module.dist, "all_reduce", reduce)
    assert loss_module._data_parallel_group_and_size() == (group, 2)
    logits = torch.randn(1, 1, 3, 12, requires_grad=True)
    outputs = DSparkForwardOutput(
        logits,
        torch.zeros(1, 1, 3, dtype=torch.long),
        torch.ones(1, 1, 3, dtype=torch.bool),
        torch.ones(1, 1, dtype=torch.bool),
    )
    config = replace(config, l1_loss_alpha=0, confidence_head_alpha=0)
    actual, _ = compute_dspark_loss(outputs=outputs, config=config)
    monkeypatch.setattr(loss_module.dist, "is_initialized", lambda: False)
    local, _ = compute_dspark_loss(outputs=outputs, config=config)
    torch.testing.assert_close(actual, local)
    assert calls == [group] * 3


def test_hidden_capture_order_detach_and_hook_cleanup(monkeypatch):
    from vime.backends.megatron_utils.dspark.hidden_capture import HiddenStateCapture

    utils = types.ModuleType("megatron.core.utils")
    utils.unwrap_model = lambda model: model
    monkeypatch.setitem(sys.modules, "megatron.core.utils", utils)
    policy = nn.Module()
    policy.embedding = nn.Embedding(12, 8)
    policy.decoder = nn.Module()
    policy.decoder.layers = nn.ModuleList([nn.Linear(8, 8) for _ in range(3)])
    capture = HiddenStateCapture(policy, (0, 2))
    with capture.capture_context():
        hidden = policy.embedding(torch.tensor([[1], [2], [3]]))
        reference = []
        for layer in policy.decoder.layers:
            hidden = layer(hidden)
            reference.append(hidden)
    states = capture.get_captured_states()
    torch.testing.assert_close(states.target_hidden_states, torch.cat([reference[0], reference[2]], -1))
    assert not states.target_hidden_states.requires_grad
    assert all(not module._forward_hooks for module in policy.modules())
    with pytest.raises(RuntimeError, match="forward failure"), capture.capture_context():
        raise RuntimeError("forward failure")
    assert all(not module._forward_hooks for module in policy.modules())

"""Real Megatron forward/TP=1 backward checks for removing only the BF16 cast."""
import tempfile

import pytest
import torch
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint

NUM_GPUS = 0


@pytest.fixture(scope="module")
def tp_group():
    pytest.importorskip("megatron.core.fusions.fused_cross_entropy")
    with tempfile.TemporaryDirectory(prefix="vime_fp32_ce_") as directory:
        dist.init_process_group("gloo", init_method=f"file://{directory}/pg", rank=0, world_size=1)
        try:
            yield dist.group.WORLD
        finally:
            dist.destroy_process_group()


def legacy_logprob(x, tokens, group):
    from megatron.core.fusions.fused_cross_entropy import fused_vocab_parallel_cross_entropy
    return -fused_vocab_parallel_cross_entropy(x.unsqueeze(1), tokens.unsqueeze(1), group)


@pytest.mark.parametrize("scale", [1.0, 10.0])
def test_exact_forward_and_only_backward_rounding_removed(monkeypatch, tp_group, scale):
    from vime.utils.ppo_utils import compute_log_probs
    monkeypatch.delenv("VIME_LEGACY_LOGPROB_BF16", raising=False)
    torch.manual_seed(19)
    initial = torch.randn(19, 127) * scale
    tokens = torch.randint(127, (19,))
    upstream = torch.linspace(-0.1234567, 0.2345678, 19).unsqueeze(1)
    new = initial.clone().requires_grad_()
    old = initial.clone().requires_grad_()
    ref = initial.clone().requires_grad_()
    new_lp = compute_log_probs(new.clone(), tokens, tp_group)
    old_lp = legacy_logprob(old.clone(), tokens, tp_group)
    ref_lp = ref.log_softmax(-1).gather(-1, tokens[:, None])
    assert torch.equal(new_lp, old_lp)
    new_lp.backward(upstream)
    old_lp.backward(upstream)
    ref_lp.backward(upstream)
    assert new.grad.dtype == torch.float32
    assert torch.equal(old.grad, new.grad.bfloat16().float())
    assert not torch.equal(old.grad, new.grad)
    torch.testing.assert_close(new.grad, ref.grad, atol=1e-7, rtol=1e-5)


@pytest.mark.parametrize("entropy_enabled", [False, True])
@pytest.mark.parametrize("use_checkpoint", [False, True])
def test_combined_gradient_and_adam_update(monkeypatch, tp_group, entropy_enabled, use_checkpoint):
    from vime.utils.ppo_utils import compute_log_probs, compute_entropy_from_logits
    monkeypatch.delenv("VIME_LEGACY_LOGPROB_BF16", raising=False)
    torch.manual_seed(7)
    p = torch.nn.Parameter(torch.randn(13, 71))
    reference = torch.nn.Parameter(p.detach().clone())
    tokens = torch.randint(71, (13,))
    upstream = torch.linspace(-0.2, 0.3, 13)
    def loss(x):
        lp = compute_log_probs(x.clone(), tokens, tp_group).flatten()
        result = (lp * upstream).sum()
        if entropy_enabled:
            result = result - 0.001 * compute_entropy_from_logits(x.clone(), tp_group).sum()
        return result
    actual = checkpoint(loss, p, use_reentrant=False) if use_checkpoint else loss(p)
    logp = reference.log_softmax(-1)
    expected = (logp.gather(-1, tokens[:, None]).flatten() * upstream).sum()
    if entropy_enabled:
        expected = expected + 0.001 * (logp.exp() * logp).sum()
    actual.backward()
    expected.backward()
    torch.testing.assert_close(p.grad, reference.grad, atol=1e-7, rtol=1e-5)
    for parameter in [p, reference]:
        torch.optim.AdamW([parameter], lr=5e-6, betas=(0.9, 0.98), weight_decay=0.1).step()
    torch.testing.assert_close(p, reference, atol=1e-7, rtol=1e-6)


def test_rollback_restores_legacy_forward_and_gradient(monkeypatch, tp_group):
    from vime.utils.ppo_utils import compute_log_probs
    monkeypatch.setenv("VIME_LEGACY_LOGPROB_BF16", "1")
    torch.manual_seed(3)
    a = torch.randn(11, 31, requires_grad=True)
    b = a.detach().clone().requires_grad_()
    tokens = torch.randint(31, (11,))
    y = compute_log_probs(a.clone(), tokens, tp_group)
    ref = legacy_logprob(b.clone(), tokens, tp_group)
    y.mean().backward()
    ref.mean().backward()
    assert torch.equal(y, ref)
    assert torch.equal(a.grad, b.grad)


@pytest.mark.parametrize("path", ["separate", "fused"])
@pytest.mark.parametrize("loss_kind", ["logprob_only", "entropy_only", "zero_both"])
def test_unused_outputs_and_shared_buffer_backward(monkeypatch, tp_group, path, loss_kind):
    """Slime #2158: unused outputs materialize zeros; entropy survives in-place LP backward."""
    from vime.utils.fused_logprob_entropy import fused_logprob_entropy
    from vime.utils.ppo_utils import compute_log_probs, compute_entropy_from_logits

    monkeypatch.delenv("VIME_LEGACY_LOGPROB_BF16", raising=False)
    torch.manual_seed(43)
    x = torch.randn(11, 37, requires_grad=True)
    reference = x.detach().clone().requires_grad_()
    tokens = torch.randint(37, (11,))
    if path == "separate":
        lp = compute_log_probs(x.clone(), tokens, tp_group)
        ent = compute_entropy_from_logits(x.clone(), tp_group)
    else:
        lp, ent = fused_logprob_entropy(x, tokens, tp_group, with_entropy=True)
    logp = reference.log_softmax(-1)
    ref_lp = logp.gather(-1, tokens[:, None])
    ref_ent = -(logp.exp() * logp).sum(-1)
    if loss_kind == "logprob_only":
        loss, expected = lp.mean(), ref_lp.mean()
    elif loss_kind == "entropy_only":
        loss, expected = ent.mean(), ref_ent.mean()
    else:
        loss, expected = 0 * (lp.sum() + ent.sum()), 0 * (ref_lp.sum() + ref_ent.sum())
    loss.backward()
    expected.backward()
    torch.testing.assert_close(x.grad, reference.grad, atol=1e-7, rtol=1e-5)


def test_legacy_switch_alone_restores_separate_checkpoint_path(monkeypatch, tp_group):
    from vime.utils.ppo_utils import chunked_logprob_entropy_from_hidden

    monkeypatch.setenv("VIME_LEGACY_LOGPROB_BF16", "1")
    torch.manual_seed(47)
    hidden = torch.randn(13, 17)
    weight = torch.randn(71, 17)
    tokens = torch.randint(71, (13,))
    results = []
    for setting in (None, "0"):
        if setting is None:
            monkeypatch.delenv("VIME_FUSED_LOGPROB_ENTROPY", raising=False)
        else:
            monkeypatch.setenv("VIME_FUSED_LOGPROB_ENTROPY", setting)
        h = hidden.clone().requires_grad_()
        w = weight.clone().requires_grad_()
        lp, ent = chunked_logprob_entropy_from_hidden(h, w, tokens, tp_group, 4, True)
        (lp.sum() - 0.001 * ent.sum()).backward()
        results.append((lp.detach(), ent.detach(), h.grad, w.grad))
    for implicit, explicit in zip(*results, strict=True):
        assert torch.equal(implicit, explicit)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))

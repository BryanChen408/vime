"""Shared-softmax loss must match independent PyTorch outputs and gradients."""
import pytest
import torch
from vime.utils.fused_logprob_entropy import fused_logprob_entropy

NUM_GPUS = 0

@pytest.mark.parametrize('entropy_enabled', [False, True])
@pytest.mark.parametrize('scale', [1., 10.])
def test_forward_and_backward(entropy_enabled, scale):
    torch.manual_seed(17)
    x=(torch.randn(13,71)*scale).requires_grad_()
    ref=x.detach().clone().requires_grad_()
    tokens=torch.randint(71,(13,))
    upstream=torch.linspace(-1,1,13)
    lp,ent=fused_logprob_entropy(x,tokens,None,entropy_enabled)
    ref_log=ref.log_softmax(-1)
    ref_lp=ref_log.gather(-1,tokens[:,None])
    ref_ent=-(ref_log.exp()*ref_log).sum(-1)
    torch.testing.assert_close(lp,ref_lp,atol=3e-6,rtol=3e-6)
    loss=(lp.flatten()*upstream).sum()
    ref_loss=(ref_lp.flatten()*upstream).sum()
    if entropy_enabled:
        torch.testing.assert_close(ent,ref_ent,atol=1e-5,rtol=1e-5)
        loss=loss+0.001*ent.sum()
        ref_loss=ref_loss+0.001*ref_ent.sum()
    else:
        assert ent is None
    loss.backward();ref_loss.backward()
    torch.testing.assert_close(x.grad,ref.grad,atol=3e-6,rtol=3e-5)


@pytest.mark.parametrize('entropy_enabled', [False, True])
@pytest.mark.parametrize('fusion_setting', [None, '1'])
def test_checkpointed_lm_head_matches_full_reference(monkeypatch, entropy_enabled, fusion_setting):
    from vime.utils.ppo_utils import chunked_logprob_entropy_from_hidden

    monkeypatch.delenv('VIME_LEGACY_LOGPROB_BF16', raising=False)
    if fusion_setting is None:
        monkeypatch.delenv('VIME_FUSED_LOGPROB_ENTROPY', raising=False)
    else:
        monkeypatch.setenv('VIME_FUSED_LOGPROB_ENTROPY', fusion_setting)
    torch.manual_seed(23)
    h=torch.randn(13,17,requires_grad=True)
    w=torch.randn(71,17,requires_grad=True)
    rh=h.detach().clone().requires_grad_()
    rw=w.detach().clone().requires_grad_()
    tokens=torch.randint(71,(13,))
    lp,ent=chunked_logprob_entropy_from_hidden(h,w,tokens,None,chunk_size=4,with_entropy=entropy_enabled)
    ref_log=(rh@rw.t()).log_softmax(-1)
    ref_lp=ref_log.gather(-1,tokens[:,None])
    ref_ent=-(ref_log.exp()*ref_log).sum(-1)
    torch.testing.assert_close(lp,ref_lp,atol=3e-6,rtol=3e-6)
    loss=lp.sum();ref_loss=ref_lp.sum()
    if entropy_enabled:
        torch.testing.assert_close(ent,ref_ent,atol=1e-5,rtol=1e-5)
        loss=loss+0.001*ent.sum();ref_loss=ref_loss+0.001*ref_ent.sum()
    loss.backward();ref_loss.backward()
    torch.testing.assert_close(h.grad,rh.grad,atol=1e-5,rtol=1e-4)
    torch.testing.assert_close(w.grad,rw.grad,atol=1e-5,rtol=1e-4)


def test_device_detection_does_not_trust_is_cuda_alias(monkeypatch):
    x=torch.randn(3,11)
    tokens=torch.tensor([0,1,2])
    def unexpected_einsum(*args, **kwargs):
        raise AssertionError('A non-CUDA tensor entered the CUDA optimization')
    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, 'is_cuda', property(lambda self: True))
        patch.setattr(torch, 'einsum', unexpected_einsum)
        lp,ent=fused_logprob_entropy(x,tokens,None)
    assert torch.isfinite(lp).all() and torch.isfinite(ent).all()

if __name__=='__main__':
    raise SystemExit(pytest.main([__file__]))

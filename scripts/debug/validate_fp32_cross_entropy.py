"""NPU TP=1/2 checks of the real CE adapter and exact legacy rollback."""
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu
from torch_npu.contrib import transfer_to_npu  # noqa: F401
from megatron.core.fusions.fused_cross_entropy import fused_vocab_parallel_cross_entropy
from vime.utils.ppo_utils import compute_log_probs, compute_entropy_from_logits, chunked_logprob_entropy_from_hidden


def error(a, b):
    delta = a.float() - b.float()
    return {'max_abs': delta.abs().max().item(), 'relative_l2': (delta.norm() / b.float().norm().clamp_min(1e-30)).item()}


def main():
    rank = int(os.environ['LOCAL_RANK'])
    torch.npu.set_device(rank)
    dist.init_process_group('hccl')
    group = dist.group.WORLD
    world = dist.get_world_size()
    results = []
    for rows, vocab, scale in [(64, 248320, 1.), (64, 248320, 5.), (7, 256, 10.)]:
        torch.manual_seed(31)
        full = (torch.randn(rows, vocab) * scale).to('npu')
        tokens = torch.randint(vocab, (rows,), device='cpu').to('npu')
        upstream = torch.linspace(-0.1234567, 0.2345678, rows, device='npu').unsqueeze(1)
        width = vocab // world
        local = full[:, rank*width:(rank+1)*width].contiguous()
        a = local.clone().requires_grad_()
        b = local.clone().requires_grad_()
        ref = full.clone().requires_grad_()
        os.environ['VIME_LEGACY_LOGPROB_BF16'] = '0'
        y = compute_log_probs(a.clone(), tokens, group)
        old = -fused_vocab_parallel_cross_entropy(b.clone().unsqueeze(1), tokens.unsqueeze(1), group)
        expected = ref.log_softmax(-1).gather(-1, tokens[:,None])
        assert torch.equal(y, old)
        y.backward(upstream); old.backward(upstream); expected.backward(upstream)
        assert torch.equal(b.grad, a.grad.bfloat16().float())
        ref_grad = ref.grad[:, rank*width:(rank+1)*width]
        torch.testing.assert_close(a.grad, ref_grad, atol=1e-7, rtol=1e-4)
        c = local.clone().requires_grad_()
        os.environ['VIME_LEGACY_LOGPROB_BF16'] = '1'
        rollback = compute_log_probs(c.clone(), tokens, group)
        rollback.backward(upstream)
        assert torch.equal(rollback, old) and torch.equal(c.grad, b.grad)
        results.append({'rows': rows, 'vocab': vocab, 'scale': scale, 'forward_bitwise_equal': True,
                        'legacy_equals_rounded_new': True, 'rollback_bitwise_equal': True,
                        'gradient_vs_fp32_reference': error(a.grad, ref_grad)})
    # Check the actual checkpointed LM-head + entropy path, with BF16 inputs.
    torch.manual_seed(41)
    h = torch.randn(129, 128, device='npu', dtype=torch.bfloat16)
    w = torch.randn(1024 // world, 128, device='npu', dtype=torch.bfloat16)
    t = torch.arange(129, device='npu') % 1024
    outputs = []
    os.environ['VIME_FUSED_LOGPROB_ENTROPY'] = '0'
    for legacy in ['1', '0']:
        os.environ['VIME_LEGACY_LOGPROB_BF16'] = legacy
        x = h.clone().requires_grad_(); p = w.clone().requires_grad_()
        lp, ent = chunked_logprob_entropy_from_hidden(x, p, t, group, chunk_size=64, with_entropy=True)
        (-lp.mean() - 0.001*ent.mean()).backward()
        assert torch.isfinite(x.grad).all() and torch.isfinite(p.grad).all()
        outputs.append((lp.detach(), ent.detach(), x.grad, p.grad))
    assert torch.equal(outputs[0][0], outputs[1][0])
    assert torch.equal(outputs[0][1], outputs[1][1])
    payload = {'rank': rank, 'tp_size': world, 'cases': results,
               'checkpoint_forward_bitwise_equal': True,
               'checkpoint_hidden_gradient_change': error(outputs[1][2], outputs[0][2]),
               'checkpoint_weight_gradient_change': error(outputs[1][3], outputs[0][3])}
    path = Path(os.environ['VALIDATION_DIR']) / f'tp{world}_rank{rank}.json'
    path.write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload), flush=True)
    dist.destroy_process_group()


if __name__ == '__main__':
    main()

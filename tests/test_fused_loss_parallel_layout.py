"""Exercise real packed loss, CP indexing, and backward with virtual CP ranks.

This validates loss-layer math, not GDN/ring/HCCL or pipeline transport.
"""
from argparse import Namespace

import pytest
import torch
import torch.nn.functional as F

NUM_GPUS = 0


@pytest.mark.parametrize('cp_size', [1, 2, 8, 16])
@pytest.mark.parametrize('microbatch_split', [False, True])
@pytest.mark.parametrize('response_sparse', [False, True])
def test_fused_grpo_tis_matches_unsharded_reference(monkeypatch, cp_size, microbatch_split, response_sparse):
    pytest.importorskip('megatron.core')
    from megatron.core import mpu
    from vime.backends.megatron_utils import loss as production
    from vime.backends.megatron_utils import chunked_lm_head_patch
    from vime.backends.megatron_utils.cp_utils import slice_log_prob_with_cp

    monkeypatch.setenv('VIME_FUSED_LOGPROB_ENTROPY', '1')
    monkeypatch.delenv('VIME_SAVE_TIS_LOGPROBS', raising=False)
    state = {'rank': 0}
    monkeypatch.setattr(mpu, 'get_context_parallel_world_size', lambda: cp_size)
    monkeypatch.setattr(mpu, 'get_context_parallel_rank', lambda: state['rank'])
    monkeypatch.setattr(mpu, 'get_tensor_model_parallel_group', lambda: None)
    monkeypatch.setattr(mpu, 'get_data_parallel_world_size', lambda **kw: cp_size)
    torch.manual_seed(67)
    lengths = [33, 95, 257]
    responses = [1, 2, 0] if response_sparse else [9, 47, 129]
    hidden = [torch.randn(n, 11, requires_grad=True) for n in lengths]
    ref_hidden = [x.detach().clone().requires_grad_() for x in hidden]
    weight = (torch.randn(73, 11) * 0.1).requires_grad_()
    ref_weight = weight.detach().clone().requires_grad_()
    monkeypatch.setattr(chunked_lm_head_patch, '_LM_HEAD_WEIGHT', weight)
    tokens = [torch.randint(73, (n,)) for n in lengths]
    masks = [torch.ones(n) for n in responses]
    if not response_sparse:
        masks[0][::3] = 0
        masks[1][::5] = 0
        masks[2].zero_()
    shared_denom = masks[0].sum() + masks[1].sum()
    denoms = [shared_denom, shared_denom, masks[2].sum().clamp_min(1)]
    adv_values = [-0.7, -0.7, 1.1]
    rollouts = []
    ref_loss = torch.zeros(())
    for h, t, n, r, mask, denom, advantage in zip(ref_hidden, tokens, lengths, responses, masks, denoms, adv_values):
        logp = (h @ ref_weight.t()).log_softmax(-1)
        selected = logp[n-r-1:n-1].gather(-1, t[n-r:n, None]).flatten()
        entropy = -(logp.exp() * logp).sum(-1)[n-r-1:n-1]
        rollouts.append(selected.detach())
        ratio = (selected-selected.detach()).exp()
        ref_loss = ref_loss + ((-ratio*advantage-0.001*entropy)*mask).sum()/denom.clamp_min(1)
    # Two trajectories, with the first two samples sharing a denominator.
    ref_loss = ref_loss / 2
    ref_loss.backward()
    args = Namespace(qkv_format='thd', allgather_cp=False, rollout_temperature=1., log_probs_chunk_size=7,
                     entropy_coef=0.001, kl_loss_coef=0., use_kl_loss=False, advantage_estimator='grpo',
                     use_rollout_logprobs=False, use_opsm=False, get_mismatch_metrics=False, use_tis=True,
                     custom_tis_function_path=None, tis_clip=2., tis_clip_low=0., eps_clip=0.2, eps_clip_high=0.2,
                     calculate_per_token_loss=False, loss_type='policy_loss', recompute_loss_function=False)
    batches = [[i] for i in range(3)] if microbatch_split else [list(range(3))]
    losses = []
    zero_response_ranks = 0
    for rank in range(cp_size):
        state['rank'] = rank
        rank_response_count = 0
        for ids in batches:
            pieces = []
            for i in ids:
                if cp_size == 1:
                    pieces.append(hidden[i])
                else:
                    chunk = (lengths[i]+2*cp_size-1)//(2*cp_size)
                    padded = F.pad(hidden[i], (0, 0, 0, 2*cp_size*chunk-lengths[i]))
                    pieces.append(torch.cat([padded[rank*chunk:(rank+1)*chunk],
                                             padded[(2*cp_size-1-rank)*chunk:(2*cp_size-rank)*chunk]]))
            local = torch.cat(pieces)
            # Production data loader pads the end of the packed stream to 128 tokens.
            local = F.pad(local, (0, 0, 0, (-len(local)) % 128)).unsqueeze(0)
            advantages = [slice_log_prob_with_cp(torch.full((responses[i],), adv_values[i]), lengths[i], responses[i]) for i in ids]
            rank_response_count += sum(x.numel() for x in advantages)
            batch = dict(total_lengths=[lengths[i] for i in ids], response_lengths=[responses[i] for i in ids],
                         unconcat_tokens=[tokens[i] for i in ids], loss_masks=[masks[i] for i in ids],
                         rollout_mask_sums=[denoms[i] for i in ids], advantages=advantages,
                         rollout_log_probs=[slice_log_prob_with_cp(rollouts[i], lengths[i], responses[i]) for i in ids])
            scaled, normalizer, _ = production.loss_function(args, batch, len(batches), 2, local)
            # Megatron microbatch division and DP-with-CP gradient averaging.
            effective = scaled / normalizer / len(batches) / cp_size
            losses.append(effective.detach())
            effective.backward()
        zero_response_ranks += rank_response_count == 0
    torch.testing.assert_close(sum(losses), ref_loss.detach(), atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(weight.grad, ref_weight.grad, atol=2e-6, rtol=2e-5)
    for actual, expected in zip(hidden, ref_hidden):
        torch.testing.assert_close(actual.grad, expected.grad, atol=2e-6, rtol=2e-5)
    if response_sparse and cp_size > 1:
        assert zero_response_ranks > 0


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__]))

"""CPU distributed check: vocab reductions must use TP subgroups, not WORLD."""
import json
import time
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

NUM_GPUS = 0


def _worker(rank, rendezvous, output):
    from datetime import timedelta
    from vime.utils.fused_logprob_entropy import fused_logprob_entropy
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method=rendezvous, rank=rank, world_size=4,
                            timeout=timedelta(seconds=45))
    try:
        groups = [dist.new_group([0, 1]), dist.new_group([2, 3])]
        group_id, tp_rank = rank // 2, rank % 2
        group = groups[group_id]
        # Different row counts and samples per subgroup reveal accidental WORLD reductions.
        torch.manual_seed(71 + group_id)
        rows, width = 13 + 6 * group_id, 73
        full = torch.randn(rows, 2 * width) * 2
        tokens = torch.randint(2 * width, (rows,))
        local = full[:, tp_rank*width:(tp_rank+1)*width].clone().requires_grad_()
        reference = full.clone().requires_grad_()
        lp, entropy = fused_logprob_entropy(local, tokens, group, True)
        ref_log = reference.log_softmax(-1)
        ref_lp = ref_log.gather(-1, tokens[:, None])
        ref_entropy = -(ref_log.exp() * ref_log).sum(-1)
        torch.testing.assert_close(lp, ref_lp, atol=2e-6, rtol=2e-6)
        torch.testing.assert_close(entropy, ref_entropy, atol=2e-6, rtol=2e-6)
        weights = torch.linspace(-0.2, 0.3, rows)
        (lp.flatten()*weights - 0.001*entropy).sum().backward()
        (ref_lp.flatten()*weights - 0.001*ref_entropy).sum().backward()
        expected = reference.grad[:, tp_rank*width:(tp_rank+1)*width]
        torch.testing.assert_close(local.grad, expected, atol=1e-7, rtol=1e-5)
        Path(output, f'{rank}.json').write_text(json.dumps({'tp_rank':tp_rank,'group':group_id,'passed':True}))
    finally:
        dist.destroy_process_group()


def test_fused_loss_uses_independent_tp_groups(tmp_path):
    context = mp.spawn(_worker, args=(f'file://{tmp_path}/rendezvous',str(tmp_path)), nprocs=4, join=False)
    deadline = time.monotonic() + 120
    try:
        while not context.join(timeout=1):
            if time.monotonic() > deadline:
                pytest.fail('TP subgroup test timed out')
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
        for process in context.processes:
            process.join(timeout=5)
    assert len(list(tmp_path.glob('*.json'))) == 4


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__]))

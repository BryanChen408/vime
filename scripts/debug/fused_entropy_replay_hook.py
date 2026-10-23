"""Opt-in experiment hook: sampled parameters/gradients and step timing, no model mutation."""
import json
import os
import time
from pathlib import Path
import torch


def snapshot(model, gradients=False):
    result={}
    for chunk_i,chunk in enumerate(model):
        for name,p in chunk.named_parameters():
            value=getattr(p,'main_grad',None) if gradients else p
            if value is None: continue
            flat=value.detach().reshape(-1)
            stride=max(1,flat.numel()//128)
            result[f'{chunk_i}:{name}']={'shape':tuple(p.shape),'values':flat[::stride][:128].cpu().clone()}
    return result


def before_step(args, rollout_id, step_id, model, optimizer, scheduler):
    root=Path(os.environ['VIME_AB_OUTPUT']);root.mkdir(parents=True,exist_ok=True)
    os.environ['VIME_SAVE_TIS_LOGPROBS']=str(root.parent/'tis')
    rank=torch.distributed.get_rank()
    if not hasattr(optimizer,'_ab_original_step'):
        optimizer._ab_original_step=optimizer.step
        def wrapped_step(*a,**kw):
            gradients=snapshot(model,True)
            result=optimizer._ab_original_step(*a,**kw)
            torch.npu.synchronize()
            elapsed=time.perf_counter()-optimizer._ab_started
            stats={'rank':rank,'rollout_id':optimizer._ab_rollout,'step_id':optimizer._ab_step,
                   'seconds_including_grad_sample':elapsed,
                   'peak_allocated_mb':torch.npu.max_memory_allocated()/2**20,
                   'peak_reserved_mb':torch.npu.max_memory_reserved()/2**20,
                   'fused':os.environ.get('VIME_FUSED_LOGPROB_ENTROPY',
                       '0' if os.environ.get('VIME_LEGACY_LOGPROB_BF16','0') == '1' else '1')}
            torch.save({'stats':stats,'parameters':snapshot(model),'gradient_samples':gradients},
                       root/f'after_r{optimizer._ab_rollout}_s{optimizer._ab_step}_rank{rank}.pt')
            print('[FUSED_AB] '+json.dumps(stats),flush=True)
            return result
        optimizer.step=wrapped_step
        torch.save(snapshot(model),root/f'initial_rank{rank}.pt')
    optimizer._ab_rollout=rollout_id;optimizer._ab_step=step_id
    torch.npu.synchronize();torch.npu.reset_peak_memory_stats()
    optimizer._ab_started=time.perf_counter()

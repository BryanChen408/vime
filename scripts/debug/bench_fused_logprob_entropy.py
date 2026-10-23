"""NPU A/B of the actual separate and shared-softmax loss implementations."""
import argparse
import json
import os
import statistics
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401

from vime.utils.ppo_utils import compute_log_probs, compute_entropy_from_logits, chunked_logprob_entropy_from_hidden
from vime.utils.fused_logprob_entropy import fused_logprob_entropy


def difference(a, b):
    a, b = a.float(), b.float()
    delta = a - b
    return dict(max_abs=delta.abs().max().item(), mean_abs=delta.abs().mean().item(),
                relative_l2=(delta.norm()/a.norm().clamp_min(1e-30)).item(),
                unequal_fraction=(a != b).float().mean().item())


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--output', required=True)
    ap.add_argument('--device', type=int, default=0)
    ap.add_argument('--vocab', type=int, default=248320)
    ap.add_argument('--transfer-to-npu', action='store_true')
    args=ap.parse_args()
    # This experiment's baseline is the original BF16-rounding implementation.
    os.environ['VIME_LEGACY_LOGPROB_BF16'] = '1'
    if args.transfer_to_npu:
        import torch_npu.contrib.transfer_to_npu  # noqa: F401
    torch.npu.set_device(args.device)
    torch.manual_seed(20261023)
    dist.init_process_group('hccl', init_method='tcp://127.0.0.1:29763', rank=0, world_size=1)
    group=dist.group.WORLD
    report={'torch':torch.__version__, 'device':args.device, 'vocab':args.vocab,
            'transfer_to_npu':args.transfer_to_npu,'cases':[]}
    for rows, scale in [(64,1.),(64,5.),(257,1.)]:
        initial=(torch.randn(rows,args.vocab,device='npu')*scale).bfloat16().float()
        tokens=torch.randint(args.vocab,(rows,),device='npu')
        advantages=torch.linspace(-1,1,rows,device='npu')
        outputs=[]
        for mode in ['baseline','fused']:
            x=initial.clone().requires_grad_()
            if mode=='baseline':
                lp=compute_log_probs(x.clone(),tokens,group)
                ent=compute_entropy_from_logits(x.clone(),group)
            else:
                lp,ent=fused_logprob_entropy(x,tokens,group)
            loss=(-lp.flatten()*advantages-0.001*ent).mean()
            loss.backward()
            outputs.append((lp.detach(),ent.detach(),x.grad.detach(),float(loss)))
        a,b=outputs
        row={'rows':rows,'scale':scale,'logprob':difference(a[0],b[0]),'entropy':difference(a[1],b[1]),
             'logit_gradient':difference(a[2],b[2]),'losses':[a[3],b[3]]}
        timings={}
        del outputs,a,b,x
        for mode in ['baseline','fused']:
            samples=[]
            torch.npu.empty_cache()
            torch.npu.reset_peak_memory_stats()
            base=torch.npu.memory_allocated()
            for repeat in range(12):
                x=initial.clone().requires_grad_()
                torch.npu.synchronize(); start=time.perf_counter()
                if mode=='baseline':
                    lp=compute_log_probs(x.clone(),tokens,group)
                    ent=compute_entropy_from_logits(x.clone(),group)
                else:
                    lp,ent=fused_logprob_entropy(x,tokens,group)
                (-lp.flatten()*advantages-0.001*ent).mean().backward()
                torch.npu.synchronize()
                if repeat>=3: samples.append((time.perf_counter()-start)*1000)
                del lp,ent,x
            timings[mode]={'median_ms':statistics.median(samples),'all_ms':samples,
                           'peak_extra_mb':(torch.npu.max_memory_allocated()-base)/2**20}
        row['timings']=timings
        report['cases'].append(row)
        Path(args.output).write_text(json.dumps(report,indent=2))
        print(json.dumps(row),flush=True)
        del initial
    dist.destroy_process_group()

if __name__=='__main__':
    main()

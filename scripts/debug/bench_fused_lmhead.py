"""Actual Qwen LM-head weights: A/B outputs, gradients, AdamW update, timing."""
import json, os, time, statistics, argparse
from pathlib import Path
import torch
import torch.distributed as dist
import torch_npu
from safetensors import safe_open
from vime.utils.ppo_utils import chunked_logprob_entropy_from_hidden
from bench_fused_logprob_entropy import difference

p=argparse.ArgumentParser();p.add_argument('--output',required=True);args=p.parse_args()
os.environ['VIME_LEGACY_LOGPROB_BF16'] = '1'
torch.npu.set_device(0);torch.manual_seed(1234)
dist.init_process_group('hccl',init_method='tcp://127.0.0.1:29764',rank=0,world_size=1)
with safe_open('/home/docker/Qwen3.6-35B-A3B-agentical-ascendc-hf-YaRN-525k-15020-bf16/model-00026-of-00026.safetensors',framework='pt',device='cpu') as f:
    initial=f.get_tensor('lm_head.weight').to('npu')
report={'weight_shape':list(initial.shape),'cases':[]}
for rows in [256,1024]:
    hidden=torch.randn(rows,initial.shape[1],device='npu',dtype=torch.bfloat16)
    tokens=torch.randint(initial.shape[0],(rows,),device='npu')
    adv=torch.linspace(-1,1,rows,device='npu')
    saved=[];timings={}
    for mode in ['0','1']:
        os.environ['VIME_FUSED_LOGPROB_ENTROPY']=mode
        w=initial.clone().requires_grad_();h=hidden.clone().requires_grad_()
        lp,ent=chunked_logprob_entropy_from_hidden(h,w,tokens,dist.group.WORLD,64,True)
        (-lp.flatten()*adv-0.001*ent).mean().backward()
        # AdamW first step with FP32 master parameters and the production lr/betas/wd.
        master=w.detach().float();g=w.grad.float()
        update=-5e-6*(g/(g.abs()+1e-8)+0.1*master)
        after=master+update
        saved.append(dict(lp=lp.detach().cpu(),entropy=ent.detach().cpu(),hidden_grad=h.grad.cpu(),
                          weight_grad=w.grad.cpu(),update=update.cpu(),after=after.cpu(),after_bf16=after.bfloat16().cpu()))
        del master,g,update,after,lp,ent,h,w
        samples=[];torch.npu.empty_cache();base=torch.npu.memory_allocated();torch.npu.reset_peak_memory_stats()
        w=initial.clone().requires_grad_()
        for i in range(7):
            w.grad=None;h=hidden.clone().requires_grad_()
            torch.npu.synchronize();start=time.perf_counter()
            lp,ent=chunked_logprob_entropy_from_hidden(h,w,tokens,dist.group.WORLD,64,True)
            (-lp.flatten()*adv-0.001*ent).mean().backward()
            torch.npu.synchronize()
            if i>=2:samples.append((time.perf_counter()-start)*1000)
            del h,lp,ent
        timings[mode]=dict(median_ms=statistics.median(samples),all_ms=samples,peak_extra_mb=(torch.npu.max_memory_allocated()-base)/2**20)
        del w
    result={'rows':rows,'timings':timings,'differences':{k:difference(saved[0][k],saved[1][k]) for k in saved[0]}}
    report['cases'].append(result);Path(args.output).write_text(json.dumps(report,indent=2));print(json.dumps(result),flush=True)
    del saved

dist.destroy_process_group()

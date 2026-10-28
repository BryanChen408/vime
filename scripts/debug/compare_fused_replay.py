"""Compare rank-local sampled parameters and response-aligned replay evidence."""
import argparse
from bisect import bisect_right
import json
from pathlib import Path
import torch


def stats(pairs):
    count=unequal=0;error_sum=error_sq=base_sq=0.;maximum=0.
    for a,b in pairs:
        a,b=a.double(),b.double()
        if a.shape!=b.shape:raise ValueError('Shape mismatch')
        diff=a-b
        count+=a.numel();unequal+=(a!=b).sum().item()
        error_sum+=diff.abs().sum().item();error_sq+=diff.square().sum().item();base_sq+=a.square().sum().item()
        if a.numel():maximum=max(maximum,diff.abs().max().item())
    return dict(count=count,max_abs=maximum,mean_abs=error_sum/max(count,1),relative_l2=(error_sq/max(base_sq,1e-300))**0.5,unequal_fraction=unequal/max(count,1))


def load(p):return torch.load(p,map_location='cpu',weights_only=False)

def compare(left,right):
    result={'left':str(left),'right':str(right),'initial':{},'updates':{},'tis':{}}
    # CP changes how many samples fit in one microbatch. Read the recorded
    # schedule instead of assuming eight microbatches per rollout.
    boundaries=[]
    for rollout in [0,1]:
        counts=[]
        for root in [left,right]:
            schedule=load(root/f'train_{rollout}_0.pt')['rollout_data']['num_microbatches']
            counts.append(sum(int(n) for n in schedule))
        if counts[0] != counts[1] or counts[0] <= 0:
            raise ValueError('Incompatible microbatch schedules')
        boundaries.append((boundaries[-1] if boundaries else 0)+counts[0])
    result['microbatch_boundaries']=boundaries
    if len(list((left/'params').glob('initial_rank*.pt'))) != 16:
        raise ValueError('Expected 16 initial rank snapshots')
    initial=[]
    for p in sorted((left/'params').glob('initial_rank*.pt')):
        a,b=load(p),load(right/'params'/p.name)
        if a.keys()!=b.keys():raise ValueError('Parameter keys mismatch')
        initial.extend((a[k]['values'],b[k]['values']) for k in a)
    result['initial']=stats(initial)
    for step in [0,1]:
        if len(list((left/'params').glob(f'after_r{step}_*.pt'))) != 16:
            raise ValueError(f'Missing rank snapshots for rollout {step}')
        params=[];grads=[];updates=[];times={str(left):[],str(right):[]};memory={str(left):[],str(right):[]}
        for p in sorted((left/'params').glob(f'after_r{step}_*.pt')):
            a,b=load(p),load(right/'params'/p.name)
            rank=a['stats']['rank']
            ia=load(left/'params'/f'initial_rank{rank}.pt');ib=load(right/'params'/f'initial_rank{rank}.pt')
            for k in a['parameters']:
                x,y=a['parameters'][k]['values'],b['parameters'][k]['values']
                params.append((x,y));updates.append((x.float()-ia[k]['values'].float(),y.float()-ib[k]['values'].float()))
            grads.extend((a['gradient_samples'][k]['values'],b['gradient_samples'][k]['values']) for k in a['gradient_samples'])
            for root,blob in [(left,a),(right,b)]:
                times[str(root)].append(blob['stats']['seconds_including_grad_sample']);memory[str(root)].append(blob['stats']['peak_allocated_mb'])
        result['updates'][step]={'parameter_samples':stats(params),'gradient_samples':stats(grads),'bf16_update_samples_from_initial':stats(updates),'seconds_by_rank':times,'peak_allocated_mb_by_rank':memory}
    pairs=[];mismatch_a=[];mismatch_b=[];by_step={}
    for p in sorted((left/'tis').glob('*.pt')):
        a,b=load(p),load(right/'tis'/p.name)
        if a['sample_token_sha256']!=b['sample_token_sha256']:raise ValueError('Token sequence mismatch')
        # Older evidence writers leave curr_iteration at zero across rollouts.
        if a['microbatch_index'] != b['microbatch_index'] or a['microbatch_index'] >= boundaries[-1]:
            raise ValueError('Invalid microbatch evidence index')
        step_pairs=by_step.setdefault(bisect_right(boundaries,a['microbatch_index']),[[],[],[]])
        for x,y,r,mask in zip(a['current_log_probs'],b['current_log_probs'],a['rollout_log_probs'],a['local_loss_masks'],strict=True):
            mask=mask.bool();pairs.append((x[mask],y[mask]));mismatch_a.append((r[mask],x[mask]));mismatch_b.append((r[mask],y[mask]))
            step_pairs[0].append((x[mask],y[mask]));step_pairs[1].append((r[mask],x[mask]));step_pairs[2].append((r[mask],y[mask]))
    if not pairs or sum(a.numel() for a,b in pairs) == 0:
        raise ValueError('Missing trainable-token evidence')
    result['tis']={'train_ab':stats(pairs),'baseline_vs_recorded_rollout':stats(mismatch_a),'fused_vs_recorded_rollout':stats(mismatch_b)}
    result['tis_by_step']={step:{'train_ab':stats(p[0]),'baseline_vs_recorded_rollout':stats(p[1]),'fused_vs_recorded_rollout':stats(p[2])} for step,p in by_step.items()}
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('left',type=Path);p.add_argument('right',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    result=compare(a.left,a.right);a.output.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

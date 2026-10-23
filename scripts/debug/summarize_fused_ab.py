"""Collect measured A/B results without interpreting missing runs as successes."""
import ast
import hashlib
import json
import re
from pathlib import Path

root=Path('/workspace/vime/output/fused_entropy_ab')
report={'experiment':json.loads((root/'experiment.json').read_text()),'runs':{},'comparisons':{}}
for name in ['operator','operator_production_adapter','operator_npu_adapted','lmhead']:
    p=root/(name+'.json')
    if p.exists():report[name]=json.loads(p.read_text())
for name in ['baseline','fused','baseline_repeat','fused_npu']:
    p=root/name/'train.log'
    if not p.exists():continue
    text=p.read_text();metrics=[];perf=[]
    for line in text.splitlines():
        for pattern,target in [(r'model.py:\d+ - step (\d+): (\{.*\})',metrics),(r'train_metric_utils.py:\d+ - perf (\d+): (\{.*\})',perf)]:
            m=re.search(pattern,line)
            if m:target.append({'step':int(m[1]),**ast.literal_eval(m[2])})
    fwd={}
    for kind in ['pre-fwd-bwd','post-fwd-bwd']:
        fwd[kind]=re.findall(r'\[(2026-[^\]]+)\].*\[MEM '+kind+r'\] step=\d+ rank=0 ',text)
    report['runs'][name]={'metrics':metrics,'performance':perf,'rank0_forward_backward_timestamps':fwd}
for name in ['replay_comparison','baseline_repeat_comparison','repeat_vs_fused_comparison','npu_replay_comparison','repeat_vs_npu_comparison']:
    p=root/(name+'.json')
    if p.exists():report['comparisons'][name]=json.loads(p.read_text())
files=['vime/utils/fused_logprob_entropy.py','vime/utils/ppo_utils.py','scripts/debug/bench_fused_logprob_entropy.py','scripts/debug/bench_fused_lmhead.py','scripts/debug/fused_entropy_replay_hook.py','scripts/debug/compare_fused_replay.py','tests/test_fused_logprob_entropy.py']
report['source_sha256']={p:hashlib.sha256(Path('/workspace/vime',p).read_bytes()).hexdigest() for p in files}
(root/'summary.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
print('Saved',root/'summary.json')

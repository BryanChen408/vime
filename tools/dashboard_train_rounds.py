"""Summarize actual scheduled training samples for the dashboard (CPU only)."""
import argparse
import fcntl
import json
import math
import os
import statistics
from pathlib import Path


def summarize(samples, selected, rid):
    rows = {}
    matched = {}
    for s in samples:
        key = (s['index'], s.get('rollout_id'))
        if key not in selected:
            continue
        polar = (s.get('metadata') or {}).get('polar') or {}
        trajectory = polar.get('trajectory_metadata') or {}
        evaluation = trajectory.get('evaluation') or {}
        op = (evaluation.get('op_name') or (polar.get('result_metadata') or {}).get('op_name')
              or (trajectory.get('task_metadata') or {}).get('op_name') or '未知算子')
        success = evaluation.get('success')
        success = success if isinstance(success, bool) else None
        speed = evaluation.get('speedup_vs_torch')
        speed = speed if (success is True and isinstance(speed, (int, float))
                          and not isinstance(speed, bool) and math.isfinite(speed) and speed > 0) else None
        verdict = (op, success, speed)
        if key in matched:
            if matched[key] != verdict:
                raise ValueError('Conflicting evaluation for one trajectory in rollout dump')
            continue  # Multiple traces share one trajectory's final verdict.
        matched[key] = verdict
        row = rows.setdefault(op, dict(op=op, n=0, trainable=0, solved=0, known=0, speeds=[]))
        row['n'] += 1
        row['trainable'] += selected[key]
        if isinstance(success, bool):
            row['known'] += 1
            row['solved'] += success
        if speed is not None:
            row['speeds'].append(speed)
    if set(matched) != set(selected):
        raise ValueError('Training sample IDs are missing from rollout dump')
    n = len(selected)
    for row in rows.values():
        speeds = row.pop('speeds')
        row.update(share=row['n']/n, rate=row['solved']/row['n'] if row['known']==row['n'] else None,
                   speedup_mean=sum(speeds)/len(speeds) if speeds else None,
                   speedup_max=max(speeds) if speeds else None, speedup_n=len(speeds))
    speeds = [speed for _, _, speed in matched.values() if speed is not None]
    speedup_summary = dict(threshold=1.1, valid_n=len(speeds),
                           above_target=sum(speed > 1.1 for speed in speeds),
                           median=statistics.median(speeds) if speeds else None,
                           above_10=sum(speed > 10 for speed in speeds),
                           max=max(speeds) if speeds else None)
    return dict(round=rid, n=n, trainable=sum(selected.values()), speedup_summary=speedup_summary,
                rows=sorted(rows.values(), key=lambda r: (-r['n'], r['op'])))


def atomic_write(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False))
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--dump-dir', required=True)
    ap.add_argument('--output', required=True)
    args = ap.parse_args()
    root, output = Path(args.dump_dir), Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(str(output)+'.lock', 'w') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        try:
            data = json.loads(output.read_text())
        except (OSError, ValueError):
            data = dict(polar_run=args.run, rounds=[], errors={})
        previous = {r['round']: r for r in data['rounds']}
        import torch
        torch.set_num_threads(1)
        prefix = f'vime_debug_train_{args.run}_rollout_'
        for first in sorted(root.glob(prefix+'*_0.pt')):
            rid = int(first.name[len(prefix):].split('_')[0])
            rollout = root / f'vime_debug_rollout_{args.run}_{rid}.pt'
            try:
                signature = [first.stat().st_mtime_ns, first.stat().st_size,
                             rollout.stat().st_mtime_ns, rollout.stat().st_size]
                if (rid in previous and previous[rid].get('signature') == signature
                        and previous[rid].get('speedup_summary', {}).get('threshold') == 1.1):
                    continue
                selected = {}
                target = None
                for path in sorted(root.glob(prefix+f'{rid}_*.pt'), key=lambda p: int(p.stem.rsplit('_', 1)[1])):
                    d = torch.load(path, map_location='cpu', weights_only=False, mmap=True)['rollout_data']
                    target = sum(d['global_batch_sizes'])
                    for mb in d['micro_batch_indices']:
                        for j in mb:
                            key = (d['sample_indices'][j], d['rollout_ids'][j])
                            selected[key] = selected.get(key, False) or bool(d['loss_masks'][j].any())
                    del d
                    if len({key[1] for key in selected}) >= target:
                        break
                if len({key[1] for key in selected}) != target:
                    raise ValueError('Training partitions incomplete; waiting for remaining ranks')
                samples = torch.load(rollout, map_location='cpu', weights_only=False, mmap=True)['samples']
                row = summarize(samples, selected, rid)
                row['signature'] = signature
                del samples
                previous[rid] = row
                data['errors'].pop(str(rid), None)
            except Exception as exc:
                data['errors'][str(rid)] = type(exc).__name__ + ': ' + str(exc)[:160]
            data['rounds'] = [previous[r] for r in sorted(previous)]
            atomic_write(output, data)
        atomic_write(output, data)


if __name__ == '__main__':
    main()

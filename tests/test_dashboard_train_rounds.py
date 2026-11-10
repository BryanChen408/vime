"""Dashboard-only trajectory aggregation; no model or NPU required."""
import copy
import importlib.util
from pathlib import Path
import json
import sys
from types import SimpleNamespace

import pytest

# Megatron also has a tools package; load the dashboard script by its path.
_spec = importlib.util.spec_from_file_location(
    "dashboard_train_rounds", Path(__file__).resolve().parents[1] / "tools/dashboard_train_rounds.py"
)
dashboard = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dashboard)


def sample(index=1, rid=11, success=True, speed=2.0, op='op'):
    return {'index': index, 'rollout_id': rid, 'response': 'first trace',
            'metadata': {'polar': {'trajectory_metadata': {'evaluation': {
                'op_name': op, 'success': success, 'speedup_vs_torch': speed}}}}}


def test_multiple_traces_count_one_trajectory_and_one_speed():
    first = sample()
    second = copy.deepcopy(first)
    second['response'] = 'second trace with different tokens'
    other = sample(index=2, rid=12, success=False, speed=None)
    result = dashboard.summarize([first, second, other], {(1, 11): True, (2, 12): False}, 10)
    assert result['n'] == 2 and result['trainable'] == 1
    assert result['rows'] == [dict(op='op', n=2, trainable=1, solved=1, known=2,
                                  share=1.0, rate=0.5, speedup_mean=2.0,
                                  speedup_max=2.0, speedup_n=1)]


@pytest.mark.parametrize('change', [{'op_name': 'different'}, {'success': False}, {'speedup_vs_torch': 3.0}])
def test_conflicting_trajectory_verdict_still_reports_error(change):
    first = sample()
    second = copy.deepcopy(first)
    second['metadata']['polar']['trajectory_metadata']['evaluation'].update(change)
    with pytest.raises(ValueError, match='Conflicting evaluation'):
        dashboard.summarize([first, second], {(1, 11): True}, 10)


def test_missing_verdict_is_not_counted_as_a_known_failure():
    first = sample(success=None, speed=None)
    result = dashboard.summarize([first, copy.deepcopy(first)], {(1, 11): False}, 10)
    row = result['rows'][0]
    assert row['known'] == 0 and row['rate'] is None and row['speedup_n'] == 0


def test_missing_selected_trajectory_is_not_silently_ignored():
    with pytest.raises(ValueError, match='missing from rollout dump'):
        dashboard.summarize([sample()], {(1, 11): True, (2, 12): True}, 10)


@pytest.mark.parametrize('masks', [(True, False), (False, True), (False, False)])
def test_main_aggregates_trainability_without_last_trace_overwrite(tmp_path, monkeypatch, masks):
    run = 'test-run'
    train = tmp_path / f'vime_debug_train_{run}_rollout_10_0.pt'
    rollout = tmp_path / f'vime_debug_rollout_{run}_10.pt'
    train.touch()
    rollout.touch()
    output = tmp_path / 'summary.json'
    output.write_text(json.dumps({'polar_run': run, 'rounds': [], 'errors': {'10': 'old error'}}))
    fake_data = {'rollout_data': {'global_batch_sizes': [1], 'micro_batch_indices': [[0, 1]],
                                 'sample_indices': [1, 1], 'rollout_ids': [11, 11],
                                 'loss_masks': [SimpleNamespace(any=lambda value=v: value) for v in masks]}}
    def load(path, **kwargs):
        assert kwargs == dict(map_location='cpu', weights_only=False, mmap=True)
        return fake_data if path == train else {'samples': [sample(), sample()]}
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(set_num_threads=lambda n: None, load=load))
    monkeypatch.setattr(sys, 'argv', ['dashboard_train_rounds', '--run', run,
                                   '--dump-dir', str(tmp_path), '--output', str(output)])
    dashboard.main()
    result = json.loads(output.read_text())
    assert result['errors'] == {}
    assert result['rounds'][0]['n'] == 1
    assert result['rounds'][0]['trainable'] == int(any(masks))


def test_target_stats_deduplicate_traces_and_keep_outliers_without_mean_bias():
    samples = [sample(index=0, rid=10, speed=1.1),
               sample(index=1, rid=11, speed=1.2),
               sample(index=2, rid=12, speed=10000.0),
               sample(index=3, rid=13, success=False, speed=99999.0),
               sample(index=4, rid=14, success=True, speed=None),
               sample(index=5, rid=15, success=True, speed=float('nan'))]
    selected = {(s['index'], s['rollout_id']): True for s in samples}
    result = dashboard.summarize(samples+[copy.deepcopy(samples[2])], selected, 3)
    assert result['n'] == 6
    assert result['speedup_summary'] == dict(threshold=1.1, valid_n=3,
                                           above_target=2, median=1.2, above_10=1, max=10000.0)
    assert result['rows'][0]['speedup_max'] == 10000.0


def test_old_cache_is_recomputed_for_new_speedup_statistics(tmp_path, monkeypatch):
    run = 'test-upgrade'
    train = tmp_path / f'vime_debug_train_{run}_rollout_0_0.pt'
    rollout = tmp_path / f'vime_debug_rollout_{run}_0.pt'
    train.touch(); rollout.touch()
    signature = [train.stat().st_mtime_ns, train.stat().st_size,
                 rollout.stat().st_mtime_ns, rollout.stat().st_size]
    output = tmp_path / 'summary.json'
    output.write_text(json.dumps({'polar_run': run, 'rounds': [{'round': 0, 'signature': signature}], 'errors': {}}))
    fake_data = {'rollout_data': {'global_batch_sizes': [1], 'micro_batch_indices': [[0]],
                 'sample_indices': [1], 'rollout_ids': [11],
                 'loss_masks': [SimpleNamespace(any=lambda: True)]}}
    loads = []
    def load(path, **kwargs):
        loads.append(path)
        return fake_data if path == train else {'samples': [sample(speed=1.1)]}
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(set_num_threads=lambda n: None, load=load))
    monkeypatch.setattr(sys, 'argv', ['dashboard_train_rounds', '--run', run,
                                   '--dump-dir', str(tmp_path), '--output', str(output)])
    dashboard.main()
    assert json.loads(output.read_text())['rounds'][0]['speedup_summary']['above_target'] == 0
    assert len(loads) == 2
    dashboard.main()
    assert len(loads) == 2  # An unchanged upgraded cache does not reload large dumps.

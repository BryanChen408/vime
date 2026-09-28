"""CPU checks for profiling boundaries and failure cleanup."""
import ast
import sys
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vime.utils import profile_utils as profile

NUM_GPUS = 0
ROOT = Path(__file__).resolve().parents[1]


def arguments(**overrides):
    values = dict(use_pytorch_profiler=True, profile_target=['train_step'],
                  profile_step_start=2, profile_step_end=3, profile_train_step=2,
                  record_memory_history=False)
    return SimpleNamespace(**(values | overrides))


class ProfilingTests(unittest.TestCase):
    def test_one_optimizer_update_excludes_logprobs_and_other_rounds(self):
        events = []
        prof = Mock()
        for name in ('start', 'step', 'stop'):
            getattr(prof, name).side_effect = lambda name=name: events.append(name)
        with (patch.object(profile, '_synchronize_profile_device', side_effect=lambda: events.append('sync')),
              patch.object(profile, '_create_torch_profiler', return_value=prof)):
            trainer = profile.TrainProfiler(arguments())
            for rollout in range(3):
                with trainer.stage('train_overall', rollout):
                    with trainer.stage('actor_log_probs', rollout):
                        events.append('logprobs')
                    with trainer.stage('train_actor', rollout):
                        for step in range(3):
                            with trainer.stage('train_step', rollout, step):
                                events.append((rollout, step))
                events.append('weight_sync')
        self.assertEqual(events[events.index('start')-1:events.index('stop')+1],
                         ['sync', 'start', (1, 1), 'sync', 'step', 'stop'])
        prof.start.assert_called_once()
        prof.stop.assert_called_once()

    def test_disabled_and_unselected_rank_never_sync_or_create(self):
        for enabled, rank in ((False, 0), (True, 3)):
            with (patch.object(profile.torch.distributed, 'is_initialized', return_value=True),
                  patch.object(profile.torch.distributed, 'get_rank', return_value=rank),
                  patch.dict('os.environ', {'PROFILE_RANKS': '0'}),
                  patch.object(profile, '_synchronize_profile_device') as sync,
                  patch.object(profile, '_create_torch_profiler') as factory):
                trainer = profile.TrainProfiler(arguments(use_pytorch_profiler=enabled))
                with trainer.stage('train_step', 1, 1):
                    pass
                sync.assert_not_called()
                factory.assert_not_called()

    def test_failure_always_stops(self):
        for fail_sync in (False, True):
            prof = Mock()
            with (patch.object(profile, '_synchronize_profile_device',
                               side_effect=[None, RuntimeError('sync')] if fail_sync else None),
                  patch.object(profile, '_create_torch_profiler', return_value=prof)):
                trainer = profile.TrainProfiler(arguments())
                with self.assertRaises(RuntimeError):
                    with trainer.stage('train_step', 1, 1):
                        raise RuntimeError('backward')
                prof.stop.assert_called_once()

    def test_nested_targets_rejected(self):
        for targets in (['train_overall', 'train_actor'], ['train_actor', 'train_step']):
            with self.assertRaises(ValueError):
                profile.TrainProfiler(arguments(profile_target=targets))

    def test_npu_levels_keep_original_environment_interface(self):
        fake = SimpleNamespace(profiler=Mock())
        fake.profiler.ProfilerLevel = SimpleNamespace(Level_none=-1, Level0=0, Level1=1, Level2=2)
        for level, expected in [('level_none', -1), ('level0', 0), ('level1', 1), ('level2', 2)]:
            with (patch.dict(sys.modules, {'torch_npu': fake}),
                  patch.dict('os.environ', {'PROFILE_LEVEL': level}), patch.object(profile, 'is_npu', return_value=True)):
                profile._create_torch_profiler(arguments(), 'train_step', 1)
            self.assertEqual(fake.profiler._ExperimentalConfig.call_args.kwargs['profiler_level'], expected)

    def test_rollout_window_and_partial_start_cleanup(self):
        # Load the actual context manager without Ray/NPU initialization.
        tree = ast.parse((ROOT / 'vime/ray/rollout.py').read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'RolloutManager')
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '_profile_rollout')
        ns = dict(contextmanager=contextmanager, ray=SimpleNamespace(get=lambda x: x), logger=Mock())
        exec(compile(ast.Module(body=[method], type_ignores=[]), '<rollout profiler>', 'exec'), ns)
        engines = [Mock(), Mock()]
        manager = SimpleNamespace(args=arguments(), rollout_engines=engines)
        with ns['_profile_rollout'](manager, 0):
            pass
        engines[0].start_profile.remote.assert_not_called()
        with ns['_profile_rollout'](manager, 1):
            pass
        for engine in engines:
            engine.start_profile.remote.assert_called_once_with()
            engine.stop_profile.remote.assert_called_once_with()
            engine.reset_mock()
        engines[1].start_profile.remote.side_effect = RuntimeError('lost ack')
        with self.assertRaisesRegex(RuntimeError, 'lost ack'):
            with ns['_profile_rollout'](manager, 1):
                self.fail('generation must not start')
        for engine in engines:
            engine.stop_profile.remote.assert_called_once_with()


if __name__ == '__main__':
    unittest.main()

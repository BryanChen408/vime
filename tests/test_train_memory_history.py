"""CPU-only checks: TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m unittest discover -s tests -p test_train_memory_history.py"""
import json
import os
import pickle
import shlex
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from vime.utils import profile_utils as profile


class MemoryHistoryTest(unittest.TestCase):
    def test_memory_only_success_and_failure(self):
        for mode in ("success", "oom", "dump_failure", "disabled", "other_rank"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                snapshot = {"segments": [], "device_traces": [[{"action": "oom", "size": 42}]]}
                device = Mock()
                device.memory._snapshot.return_value = snapshot
                device.memory_summary.return_value = "allocated/reserved summary"
                args = SimpleNamespace(
                    use_pytorch_profiler=False, profile_target=["train_overall"],
                    record_memory_history=mode != "disabled", profile_step_start=1,
                    profile_step_end=2, memory_recorder="torch", memory_snapshot_dir=directory,
                    memory_snapshot_path="snapshot.pickle", memory_snapshot_num_steps=1,
                )
                with (
                    patch.object(profile, "is_npu", return_value=True),
                    patch.object(profile.torch, "npu", device, create=True),
                    patch.object(profile.torch.distributed, "is_initialized", return_value=True),
                    patch.object(profile.torch.distributed, "get_rank", return_value=5),
                    patch.dict(os.environ, {"PROFILE_RANKS": "0" if mode == "other_rank" else "5"}),
                    patch.object(profile, "_create_torch_profiler") as operator_profiler,
                ):
                    profiler = profile.TrainProfiler(args)
                    if mode in ("oom", "dump_failure"):
                        error = RuntimeError("NPU out of memory: original error")
                        if mode == "dump_failure":
                            device.memory._snapshot.side_effect = OSError("disk error")
                        with self.assertRaises(RuntimeError) as raised:
                            with profiler.stage("train_overall", 0):
                                with profiler.stage("train_actor", 0):
                                    raise error
                        self.assertIs(raised.exception, error)
                        error_file, = Path(directory).glob("*.error.txt")
                        self.assertIn("stage=train_actor", error_file.read_text())
                        self.assertIn(str(error), error_file.read_text())
                    else:
                        with profiler.stage("train_overall", 0):
                            profiler.step(0)
                    operator_profiler.assert_not_called()
                    if mode in ("disabled", "other_rank"):
                        device.memory._record_memory_history.assert_not_called()
                        self.assertEqual(list(Path(directory).iterdir()), [])
                        continue
                    device.memory._snapshot.assert_called_once()
                    device.memory._record_memory_history.assert_called_with(enabled=None)
                    if mode != "dump_failure":
                        dump, = Path(directory).glob("*.pickle")
                        self.assertIn("rank5", dump.name)
                        with dump.open("rb") as stream:
                            self.assertEqual(pickle.load(stream), snapshot)
                        self.assertEqual(dump.with_suffix(".summary.txt").read_text(), device.memory_summary())

    def test_replay_dry_run(self):
        script = Path(__file__).resolve().parents[1] / "scripts/replay-qwen36-train-only.sh"
        for enabled in ("0", "1"):
            env = {**os.environ, "DRY_RUN": "1", "MEMORY_HISTORY": enabled,
                   "PROFILE_TRAIN": enabled, "PROFILE_RANKS": "5,13", "RESOURCE_LAYOUT": "ignored"}
            result = subprocess.run(["bash", str(script)], env=env, check=True, capture_output=True, text=True)
            args = shlex.split(result.stdout)
            self.assertIn("--debug-train-only", args)
            self.assertIn("--no-offload-train", args)
            self.assertNotIn("--save", args)
            self.assertEqual("--record-memory-history" in args, enabled == "1")
            self.assertEqual("--use-pytorch-profiler" in args, enabled == "1")
            actor_env = json.loads(args[args.index("--train-env-vars") + 1])
            self.assertEqual(actor_env["PROFILE_RANKS"], "5,13")


if __name__ == "__main__":
    unittest.main()

import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch_npu
import torch_npu.contrib.transfer_to_npu
from torch.optim import AdamW

sys.path.insert(0, "/workspace/vime")
from megatron.core.optimizer.cpu_offloading import HybridDeviceOptimizer
from megatron.core.optimizer.optimizer import ChainedOptimizer
from megatron.core.optimizer_param_scheduler import OptimizerParamScheduler
from vime.rollout.data_source import RolloutDataSource


def _optimizer(group_step, state_step):
    return SimpleNamespace(
        optimizer=SimpleNamespace(param_groups=[{"params": [1], "step": group_step}]),
        state={0: {"step": torch.tensor(float(state_step))}},
    )


def _chained(*optimizers):
    obj = ChainedOptimizer.__new__(ChainedOptimizer)
    obj.chained_optimizers = list(optimizers)
    return obj


def test_chained_optimizer_rejects_inconsistent_param_state_steps():
    _chained(_optimizer(16.0, 16), _optimizer(16.0, 16))._synchronize_steps()
    with pytest.raises(AssertionError, match="param_state steps"):
        _chained(_optimizer(16.0, 74), _optimizer(16.0, 1296))._synchronize_steps()
    with pytest.raises(AssertionError, match="param_group step"):
        _chained(_optimizer(16.0, 74), _optimizer(16.0, 74))._synchronize_steps()


def _cursor(tmp_path):
    obj = RolloutDataSource.__new__(RolloutDataSource)
    obj.args = SimpleNamespace(
        rollout_global_dataset=True,
        rollout_shuffle=False,
        save=str(tmp_path),
        load=str(tmp_path),
    )
    obj.epoch_id = 0
    obj.sample_group_index = 0
    obj.sample_index = 0
    obj.sample_offset = 0
    obj.metadata = {}
    obj.dataset = None
    return obj


def _advance_cursor(obj):
    obj.sample_offset += 2
    obj.sample_group_index += 1
    obj.sample_index += 8
    if obj.sample_offset >= 8:
        obj.epoch_id += 1
        obj.sample_offset = 0


def test_dataset_cursor_roundtrip_and_missing_file(tmp_path):
    expected = _cursor(tmp_path)
    expected.epoch_id = 4
    expected.sample_offset = 66
    expected.sample_group_index = 466
    expected.sample_index = 3728
    expected.save(15)

    restored = _cursor(tmp_path)
    restored.load(15)
    assert (restored.epoch_id, restored.sample_offset) == (4, 66)
    assert restored.sample_group_index == 466
    assert restored.sample_index == 3728

    missing = _cursor(tmp_path)
    missing.load(17)
    assert (missing.epoch_id, missing.sample_offset) == (0, 0)
    assert missing.sample_group_index == 0
    assert missing.sample_index == 0


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(3, 1, bias=False)
        self.dropout = torch.nn.Dropout(0.25)

    def forward(self, inputs):
        return self.dropout(self.linear(inputs)).sum()


def _scheduler(optimizer):
    return OptimizerParamScheduler(
        optimizer,
        init_lr=0.01,
        max_lr=0.01,
        min_lr=0.0,
        lr_warmup_steps=0,
        lr_decay_steps=10000,
        lr_decay_style="constant",
        start_wd=0.0,
        end_wd=0.0,
        wd_incr_steps=10000,
        wd_incr_style="constant",
    )


def _rng_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "npu": torch.cuda.get_rng_state(),
    }


def _restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state(state["npu"])


def _train_step(model, optimizer, scheduler, cursor, step):
    inputs = torch.tensor([[step, step + 1, step + 2]], dtype=torch.float32, device="npu")
    loss = model(inputs)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    scheduler.step(128)
    _advance_cursor(cursor)


def _snapshot(model, optimizer, scheduler, cursor):
    return {
        "model": {name: value.detach().cpu().clone() for name, value in model.state_dict().items()},
        "optimizer": [
            {
                key: value.detach().cpu().clone() if isinstance(value, torch.Tensor) else value
                for key, value in state.items()
            }
            for state in optimizer.state.values()
        ],
        "param_groups": [
            {key: value for key, value in group.items() if key != "params"}
            for group in optimizer.param_groups
        ],
        "scheduler": scheduler.state_dict(),
        "cursor": {
            "epoch_id": cursor.epoch_id,
            "sample_offset": cursor.sample_offset,
            "sample_group_index": cursor.sample_group_index,
            "sample_index": cursor.sample_index,
        },
        "rng": _rng_state(),
    }


def _assert_nested_equal(left, right, path="root"):
    if isinstance(left, dict):
        assert left.keys() == right.keys(), path
        for key in left:
            _assert_nested_equal(left[key], right[key], f"{path}.{key}")
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right), path
        for index, (a, b) in enumerate(zip(left, right)):
            _assert_nested_equal(a, b, f"{path}[{index}]")
    elif isinstance(left, np.ndarray):
        np.testing.assert_array_equal(left, right, err_msg=path)
    elif isinstance(left, torch.Tensor):
        torch.testing.assert_close(left, right, rtol=0, atol=0, msg=path)
    else:
        assert left == right, f"{path}: {left} != {right}"


@pytest.mark.skipif(not torch.npu.is_available(), reason="NPU is required")
def test_resume_matches_uninterrupted_training(tmp_path):
    a, c = 2, 4
    torch.manual_seed(1234)
    np.random.seed(1234)
    random.seed(1234)
    model = TinyModel().to("npu")
    optimizer = HybridDeviceOptimizer(
        list(model.parameters()),
        offload_fraction=1.0,
        cpu_optimizer_cls=AdamW,
        gpu_optimizer_cls=AdamW,
        lr=0.01,
        overlap_cpu_optimizer_d2h_h2d=True,
    )
    scheduler = _scheduler(optimizer)
    cursor = _cursor(tmp_path)
    for step in range(1, a + 1):
        _train_step(model, optimizer, scheduler, cursor, step)
    cursor.save(a)
    checkpoint = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "rng": _rng_state(),
        "iteration": a,
    }
    torch.save(checkpoint, tmp_path / "checkpoint_a.pt")
    eval_input = torch.tensor([[3.0, 4.0, 5.0]], device="npu")
    model.eval()
    with torch.no_grad():
        activation_a = model(eval_input)
    model.train()

    for step in range(a + 1, c + 1):
        _train_step(model, optimizer, scheduler, cursor, step)
    cursor.save(c)
    expected = _snapshot(model, optimizer, scheduler, cursor)

    restored_model = TinyModel().to("npu")
    restored_optimizer = HybridDeviceOptimizer(
        list(restored_model.parameters()),
        offload_fraction=1.0,
        cpu_optimizer_cls=AdamW,
        gpu_optimizer_cls=AdamW,
        lr=0.01,
        overlap_cpu_optimizer_d2h_h2d=True,
    )
    restored_scheduler = _scheduler(restored_optimizer)
    restored_cursor = _cursor(tmp_path)
    saved = torch.load(tmp_path / "checkpoint_a.pt", weights_only=False)
    restored_model.load_state_dict(saved["model"])
    restored_optimizer.load_state_dict(saved["optimizer"])
    restored_scheduler.load_state_dict(saved["scheduler"])
    restored_cursor.load(saved["iteration"])
    _restore_rng(saved["rng"])
    assert saved["iteration"] == a
    assert all(float(state["step"]) == a for state in restored_optimizer.state.values())
    assert all(state["exp_avg"].device.type == "cpu" for state in restored_optimizer.state.values())

    restored_model.eval()
    with torch.no_grad():
        restored_activation = restored_model(eval_input)
    torch.testing.assert_close(restored_activation, activation_a, rtol=0, atol=0)
    restored_model.train()

    for step in range(a + 1, c + 1):
        _train_step(restored_model, restored_optimizer, restored_scheduler, restored_cursor, step)
    restored_cursor.save(c)
    actual = _snapshot(restored_model, restored_optimizer, restored_scheduler, restored_cursor)
    _assert_nested_equal(actual["model"], expected["model"], "model")
    _assert_nested_equal(actual["optimizer"], expected["optimizer"], "optimizer")
    _assert_nested_equal(actual["param_groups"], expected["param_groups"], "param_groups")
    _assert_nested_equal(actual["scheduler"], expected["scheduler"], "scheduler")
    _assert_nested_equal(actual["cursor"], expected["cursor"], "cursor")
    _assert_nested_equal(actual["rng"], expected["rng"], "rng")

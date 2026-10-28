"""Launch contract tests: shell quoting, bootstrap/resume, and no-start checks."""

import importlib.util
import json
import os
import shlex
import subprocess
from pathlib import Path

import pytest

NUM_GPUS = 0
ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "examples/dspark/run-qwen36-35B-A3B-dspark-colocate-npu.sh"
SPEC = importlib.util.spec_from_file_location("dspark_launch", SCRIPT.with_name("launch.py"))
launch = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(launch)


def render(tmp_path, **overrides):
    env = dict(os.environ)
    for name in (
        "MODEL_DIR",
        "DSPARK_MODEL",
        "POLICY_LOAD",
        "DATA_PATH",
        "SAVE_DIR",
        "RESUME_FROM",
        "ROLLOUT_BATCH_SIZE",
        "N_SAMPLES_PER_PROMPT",
        "GLOBAL_BATCH_SIZE",
        "FREEZE_POLICY",
        "ASCEND_RT_VISIBLE_DEVICES",
        "PYTHON_BIN",
        "MAX_MODEL_LEN",
        "ROLLOUT_MAX_RESPONSE_LEN",
    ):
        env.pop(name, None)
    env.update(ASCEND_RT_VISIBLE_DEVICES="0,1,2,3,4,5,6,7", SAVE_DIR=str(tmp_path / "output"))
    env.update(overrides)
    return subprocess.run(
        ["bash", str(SCRIPT), "--print-command"], cwd=tmp_path, env=env, text=True, capture_output=True, timeout=20
    )


def value(argv, flag):
    return argv[argv.index(flag) + 1]


def test_bootstrap_command_uses_this_checkout_and_matching_qwen36_parameters(tmp_path):
    result = render(tmp_path)
    assert result.returncode == 0, result.stderr
    argv = shlex.split(result.stdout)
    assert argv[1] == str(ROOT / "train.py")
    assert "--finetune" in argv and "--no-load-optim" in argv and "--no-load-rng" in argv
    assert value(argv, "--start-rollout-id") == "0"
    assert value(argv, "--hidden-size") == "2048"
    assert value(argv, "--num-layers") == "40"
    assert value(argv, "--expert-model-parallel-size") == "8"
    assert value(argv, "--rollout-num-gpus-per-engine") == "8"
    offset = argv.index("--dspark-target-layer-ids")
    assert argv[offset + 1 : offset + 6] == ["1", "9", "19", "29", "36"]
    spec = json.loads(value(argv, "--vllm-speculative-config"))
    assert spec["num_speculative_tokens"] == 8 and spec["method"] == "dspark"
    assert value(argv, "--dspark-pretrained-model") == spec["model"] + "/model.safetensors"
    assert "--dspark-freeze-policy" in argv
    assert not (tmp_path / "output").exists()


def test_resume_and_joint_training_do_not_silently_bootstrap(tmp_path):
    result = render(tmp_path, RESUME_FROM=str(tmp_path / "training checkpoint"), FREEZE_POLICY="0")
    assert result.returncode == 0, result.stderr
    argv = shlex.split(result.stdout)
    assert value(argv, "--load") == str(tmp_path / "training checkpoint")
    assert all(
        flag not in argv
        for flag in ("--finetune", "--no-load-optim", "--no-load-rng", "--dspark-freeze-policy", "--start-rollout-id")
    )


def test_paths_with_spaces_quotes_and_shell_metacharacters_are_literal(tmp_path):
    path = str(tmp_path / 'draft "quoted" $(touch INJECTED)')
    result = render(tmp_path, DSPARK_MODEL=path)
    assert result.returncode == 0, result.stderr
    argv = shlex.split(result.stdout)
    assert json.loads(value(argv, "--vllm-speculative-config"))["model"] == path
    assert value(argv, "--dspark-pretrained-model") == path + "/model.safetensors"
    assert not (tmp_path / "INJECTED").exists()


@pytest.mark.parametrize(
    "overrides",
    [
        {"ASCEND_RT_VISIBLE_DEVICES": "0,1,2,3"},
        {"ASCEND_RT_VISIBLE_DEVICES": "0,1,2,3,4,5,6,6"},
        {"GLOBAL_BATCH_SIZE": "7"},
        {"N_SAMPLES_PER_PROMPT": "1"},
        {"MAX_MODEL_LEN": "1024"},
        {"FREEZE_POLICY": "yes"},
    ],
)
def test_invalid_layout_or_batches_fail_without_creating_output(tmp_path, overrides):
    result = render(tmp_path, **overrides)
    assert result.returncode != 0
    assert not (tmp_path / "output").exists()


def test_dependency_failure_does_not_import_driver_or_connect_ray(monkeypatch, tmp_path):
    monkeypatch.setattr(launch.sys, "argv", ["launch.py", "--run", "--"])
    monkeypatch.setattr(launch, "check_config", lambda argv: object())

    def fail():
        raise ValueError("missing DSpark model")

    monkeypatch.setattr(launch, "check_dependencies", fail)
    # Production driver/Ray are reached only after this failing gate.
    with pytest.raises(ValueError, match="missing DSpark model"):
        launch.main()


def test_config_only_skips_dependency_imports(monkeypatch):
    calls = []
    monkeypatch.setattr(launch.sys, "argv", ["launch.py", "--config-only", "--"])
    monkeypatch.setattr(launch, "check_config", lambda argv: calls.append("config"))
    monkeypatch.setattr(launch, "check_dependencies", lambda: pytest.fail("runtime imported"))
    launch.main()
    assert calls == ["config"]


def test_worker_environment_preserves_checkout_and_clears_proxy(monkeypatch):
    monkeypatch.setenv("PYTHONPATH", str(ROOT))
    monkeypatch.setenv("HCCL_BUFFSIZE", "512")
    monkeypatch.setenv("HTTP_PROXY", "http://not-for-internal-traffic")
    env = launch.runtime_env()["env_vars"]
    assert env["PYTHONPATH"] == str(ROOT)
    assert env["HCCL_BUFFSIZE"] == "512"
    assert env["HTTP_PROXY"] == ""


def test_mindspeed_registration_precedes_production_parser(monkeypatch):
    from types import SimpleNamespace

    calls = []

    def import_module(name):
        calls.append(name)
        if name == "train":
            return SimpleNamespace(parse_args=lambda: SimpleNamespace(optimization_level=0))
        return object()

    monkeypatch.setattr(launch.importlib, "import_module", import_module)
    monkeypatch.setattr(launch.sys, "argv", [])
    _, args = launch.parse_training_args(["--optimization-level", "0"])
    assert calls == ["torch_npu", "mindspeed.megatron_adaptor", "train"]
    assert args.optimization_level == 0


def test_unprepared_runtime_is_rejected(tmp_path):
    result = render(tmp_path, DSPARK_RUNTIME=str(tmp_path))
    assert result.returncode == 2
    assert "not prepared" in result.stderr


def test_cpu_guard_blocks_device_and_ray_startup_and_restores_environment(monkeypatch):
    import ray
    import torch

    from examples.dspark.cpu_guard import no_accelerators

    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7")
    with no_accelerators():
        assert os.environ["ASCEND_RT_VISIBLE_DEVICES"] == ""
        for start in (torch.npu._lazy_init, torch.cuda._lazy_init, ray.init):
            with pytest.raises(RuntimeError, match="CPU-only check forbids"):
                start()
    assert os.environ["ASCEND_RT_VISIBLE_DEVICES"] == "0,1,2,3,4,5,6,7"

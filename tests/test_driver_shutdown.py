"""Interrupt regressions without connecting to a Ray cluster or opening an NPU."""
import ast
import importlib.util
import signal
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace, ModuleType
from unittest.mock import Mock

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[1]


def load_function(path, name, scope):
    tree = ast.parse((ROOT / path).read_text())
    node = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name)
    node.decorator_list = []
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), scope)
    return scope[name]


@pytest.fixture
def shutdown(monkeypatch):
    ray = SimpleNamespace(get=Mock(), kill=Mock(), shutdown=Mock(), is_initialized=lambda: True)
    monkeypatch.setitem(sys.modules, "ray", ray)
    spec = importlib.util.spec_from_file_location("driver_shutdown_test", ROOT / "vime/utils/driver_shutdown.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("signum,code", [(signal.SIGINT, 130), (signal.SIGTERM, 143)])
def test_signal_restoration_overrides_swallowing_handler(signum, code):
    script = f"""
import importlib.util,sys,types,signal,os
sys.modules['ray']=types.ModuleType('ray')
spec=importlib.util.spec_from_file_location('shutdown', {str(ROOT / 'vime/utils/driver_shutdown.py')!r})
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
def broken(s,f):
 signal.signal(s,signal.SIG_IGN)
 os.kill(os.getpid(),s)
signal.signal({int(signum)},broken)
m.install_driver_signal_handlers()
try: os.kill(os.getpid(),{int(signum)})
except KeyboardInterrupt: sys.exit(130)
"""
    p = subprocess.run([sys.executable, "-c", script], timeout=10, capture_output=True)
    assert p.returncode == code


@pytest.mark.parametrize("polar_error,engine_error", [(False, False), (True, False), (False, True)])
def test_cleanup_is_scoped_and_shutdown_survives_errors(shutdown, monkeypatch, polar_error, engine_error):
    calls = []
    module = ModuleType("vime_bridge.rollout")
    def stop(args):
        calls.append("polar")
        if polar_error: raise RuntimeError("unreachable")
    module.interrupt_rollout = stop
    monkeypatch.setitem(sys.modules, "vime_bridge.rollout", module)
    def remote():
        calls.append("engine")
        return "ref"
    engine = SimpleNamespace(shutdown=SimpleNamespace(remote=remote))
    shutdown.ray.get.side_effect = RuntimeError("busy") if engine_error else None
    shutdown.cleanup_interrupted_driver(SimpleNamespace(polar_policy_transition_enabled=True),
                                        {"engines": [engine], "rollout_manager": "own-manager"})
    assert calls == ["polar", "engine"]
    shutdown.ray.get.assert_called_once_with(["ref"], timeout=60)
    shutdown.ray.kill.assert_called_once_with("own-manager", no_restart=True)
    shutdown.ray.shutdown.assert_called_once()


def test_partial_initialization_still_disconnects_own_job(shutdown):
    shutdown.cleanup_interrupted_driver(SimpleNamespace(), {})
    shutdown.ray.get.assert_not_called()
    shutdown.ray.kill.assert_not_called()
    shutdown.ray.shutdown.assert_called_once()


@pytest.mark.parametrize("phase,foreign,path", [
    ("serving", False, "/rollout/admin/policy/quiesce"),
    ("ready_for_training", False, "/rollout/admin/policy-transitions/t/fail"),
    ("committing", False, "/rollout/admin/policy-transitions/t/fail"),
    ("quiesced", False, None),
    ("serving", True, None),
])
def test_interrupt_polar_identity_and_phase(phase, foreign, path):
    def respond(request):
        if request.url.path == "/rollout/status":
            return httpx.Response(200, json={"policy_admission": {
                "active_namespace": "other" if foreign else "own", "active_epoch": 3, "transition_id": "t"}})
        return httpx.Response(200, json={"policy_namespace": "own", "phase": phase})
    transport = httpx.MockTransport(respond)
    post = Mock(return_value={"phase": "quiesced" if phase == "serving" else "recovery_required"})
    scope = dict(Any=object, _policy_namespace=lambda _: "own", _resolve_rollout_url=lambda _: "http://polar",
                 _policy_control_timeout=lambda _: 1, logger=Mock(), PolarRolloutSchedulerError=RuntimeError,
                 _post_policy_control=post, httpx=SimpleNamespace(Client=lambda **kw: httpx.Client(transport=transport, **kw)))
    fn = load_function("vime_bridge/rollout.py", "interrupt_rollout", scope)
    fn(SimpleNamespace())
    if path:
        assert post.call_args.args[1] == path
        if phase == "serving": assert post.call_args.kwargs["json_payload"] == {"policy_namespace": "own", "epoch": 3}
    else: post.assert_not_called()


@pytest.mark.parametrize("external", [True, False])
def test_engine_snapshot_excludes_shared_external_services(external):
    fn = load_function("vime/ray/rollout.py", "get_shutdown_engines", {})
    owner = SimpleNamespace(args=SimpleNamespace(rollout_external=external), servers={
        "s": SimpleNamespace(server_groups=[SimpleNamespace(all_engines=["owned", None, "headless"])])})
    assert fn(owner) == ([] if external else ["owned", "headless"])


@pytest.mark.parametrize("failure", [None, KeyboardInterrupt(), SystemExit(143)])
def test_training_wrapper_preserves_normal_path_and_cleans_interrupt(monkeypatch, failure):
    helpers = ModuleType("vime.utils.driver_shutdown")
    helpers.install_driver_signal_handlers = Mock()
    helpers.cleanup_interrupted_driver = Mock()
    monkeypatch.setitem(sys.modules, "vime.utils.driver_shutdown", helpers)
    run = Mock(side_effect=failure, return_value="normal")
    fn = load_function("train.py", "train", dict(logger=Mock(), _train=run))
    if failure:
        with pytest.raises(type(failure)): fn("args")
        helpers.cleanup_interrupted_driver.assert_called_once_with("args", {})
    else:
        assert fn("args") == "normal"
        helpers.cleanup_interrupted_driver.assert_not_called()
    helpers.install_driver_signal_handlers.assert_called_once()

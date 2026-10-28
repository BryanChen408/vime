"""Exercise the control wait without loading Ray/NPU training dependencies."""
import ast
import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest

SOURCE = Path(__file__).resolve().parents[1] / "vime_bridge/rollout.py"


def load_wait(responses):
    tree = ast.parse(SOURCE.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_wait_for_policy_phase")
    clock = SimpleNamespace(now=0.0)
    clock.monotonic = lambda: clock.now
    def sleep(seconds):
        clock.now += seconds
    clock.sleep = sleep
    query = Mock(side_effect=responses)
    env = {"Any": object, "time": clock, "httpx": httpx,
           "logger": logging.getLogger(__name__), "_get_policy_transition": query}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(SOURCE), "exec"), env)
    return env["_wait_for_policy_phase"], clock, query


def test_wait_survives_90_seconds_and_transport_timeout():
    wait, clock, query = load_wait(
        [{"phase": "quiescing"}] * 90
        + [httpx.ReadTimeout("delayed status"), {"phase": "admission_closed"}]
    )
    result = wait(None, "t", phases={"admission_closed"}, timeout_seconds=None)
    assert result["phase"] == "admission_closed"
    assert clock.now == 91 and query.call_count == 92


@pytest.mark.parametrize("phase", ["aborted", "failed", "recovery_required", "unknown"])
def test_unexpected_state_returns_for_caller_validation(phase):
    wait, clock, _ = load_wait([{"phase": phase}])
    assert wait(None, "t", phases={"admission_closed"}, timeout_seconds=None)["phase"] == phase
    assert clock.now == 0


def test_other_bounded_waits_keep_deadline():
    wait, clock, _ = load_wait([{"phase": "quiescing"}] * 10)
    assert wait(None, "t", phases={"serving"}, timeout_seconds=0.4)["phase"] == "quiescing"
    assert clock.now == 0.4


@pytest.mark.parametrize("error", [KeyboardInterrupt(), httpx.HTTPStatusError("rejected", request=None, response=None)])
def test_cancellation_and_protocol_rejection_propagate(error):
    wait, _, _ = load_wait([error])
    with pytest.raises(type(error)):
        wait(None, "t", phases={"admission_closed"}, timeout_seconds=None)


def test_only_update_begin_disables_wait_deadline():
    tree = ast.parse(SOURCE.read_text())
    unbounded = []
    for fn in tree.body:
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for call in ast.walk(fn):
                if isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == "_wait_for_policy_phase":
                    if any(k.arg == "timeout_seconds" and isinstance(k.value, ast.Constant) and k.value.value is None for k in call.keywords):
                        unbounded.append(fn.name)
    assert unbounded == ["_begin_policy_transition"]

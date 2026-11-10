"""Check the proposed early gate using the existing valid-session definition."""
import ast,math
from pathlib import Path
from types import SimpleNamespace as NS
import pytest
root=Path(__file__).resolve().parents[1]
names={'_trainable_token_count','_sample_session_id','_status_value','_completed_trainable_session_count','_low_complete_accept_fraction_rejection_reason'}
tree=ast.parse((root/'vime_bridge/rollout.py').read_text())
body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0)]+[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
namespace={'math':math};exec(compile(ast.fix_missing_locations(ast.Module(body=body,type_ignores=[])),'copied_vime_gate','exec'),namespace)
count=namespace['_completed_trainable_session_count']

@pytest.mark.parametrize('invalid',range(9))
def test_early_decision_cannot_discard_a_group_that_can_pass(invalid):
    # Valid terminal outcomes include reward=0; only status/mask determine validity.
    samples=[NS(session_id=str(i),metadata={},remove_sample=False,loss_mask=[0] if i<invalid else [1],reward=0.0) for i in range(8)]
    results=[NS(session_id=str(i),status='COMPLETED') for i in range(8)]
    required=math.ceil(8*.6)
    # The first invalid results arrive before all remaining sessions finish.
    confirmed=count(NS(results=results[:invalid]),samples[:invalid]);remaining=8-invalid
    reject_early=confirmed+remaining<required
    full_reject=count(NS(results=results),samples)<required
    assert reject_early==full_reject==(invalid>=4)


def test_incorrect_but_trainable_is_valid():
    result=NS(results=[NS(session_id='failed-answer',status='COMPLETED')])
    sample=NS(session_id='failed-answer',metadata={},remove_sample=False,loss_mask=[1,0,1],reward=0.0)
    assert count(result,[sample])==1

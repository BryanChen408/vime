import ast,asyncio,dataclasses,json,logging,math,threading,time
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock,Mock
import httpx,pytest
ROOT=Path(__file__).resolve().parents[1]

def worker_module():
    tree=ast.parse((ROOT/'vime_bridge/rollout.py').read_text())
    names={'_early_group_rejection_reason','_trainable_token_count','_sample_session_id','_status_value','_completed_trainable_session_count','_make_session_pool_task_id','_ReadyGroup','AsyncPolarRolloutWorker'}
    body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0)]+[n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in names]
    env={'time':time,'asyncio':asyncio,'httpx':httpx,'math':math,'logger':logging.getLogger(__name__),'dataclass':dataclasses.dataclass,'field':dataclasses.field}
    exec(compile(ast.fix_missing_locations(ast.Module(body=body,type_ignores=[])),'actual_vime_scheduler','exec'),env)
    w=env['AsyncPolarRolloutWorker'].__new__(env['AsyncPolarRolloutWorker']);w._state_lock=threading.RLock();w._ready_groups={};w._ready_group_count=0;w._rejected_group_ids=set();w._discarding_task_ids=set();w._discard_cleanup_jobs={};w._running=True;w._fatal_error=None;w._inc_metric=Mock();w.config=NS(session_pool_release_on_postrun=False,rollout_server_url='http://isolated',max_off_policy_steps=0)
    return env,w

def test_discard_cannot_reenter_ready_or_training():
    env,w=worker_module();w._mark_group_dropped(7)
    w._mark_group_ready(NS(group_id=7,samples=['must-not-train']))
    assert w.drain_completed(max_groups=1,rollout_id=0)==[]
    assert 7 in w._rejected_group_ids

@pytest.mark.parametrize('valid,invalid,remaining,reject',[(0,3,5,False),(0,4,4,True),(1,3,4,False),(1,4,3,True),(4,3,1,False)])
def test_actual_early_gate(valid,invalid,remaining,reject):
    env,_=worker_module();slots={}
    for i in range(valid+invalid):
        sample=NS(session_id=str(i),metadata={},remove_sample=False,loss_mask=[1] if i<valid else [0],reward=0)
        slots[i]=NS(task_result=NS(results=[NS(session_id=str(i),status='COMPLETED')]),samples=[sample])
    a=NS(group_size=8,completed_count=len(slots),complete=False,slots=slots)
    assert (env['_early_group_rejection_reason'](NS(min_complete_accept_fraction=.6),a) is not None)==reject

def test_pending_cleanup_reserves_capacity_even_after_poll_done():
    _,w=worker_module();w._discarding_task_ids={'a','b'}
    assert w._session_pool_admission_count({},set())==2
    assert w._session_pool_admission_count({object():NS(task_id='a')},set())==2
    w.config.session_pool_release_on_postrun=True
    assert w._session_pool_admission_count({}, {'a','normal'})==3

def test_lost_ack_and_pending_response_do_not_release_capacity_early():
    async def run():
        env,w=worker_module();w._discarding_task_ids={'a'};calls=[]
        async def handler(req):
            calls.append(req)
            assert w._discarding_task_ids=={'a'}
            if len(calls)==1:raise httpx.ReadError('lost acknowledgement')
            if len(calls)==2:return httpx.Response(409,json={'all_acknowledged':False,'cleanup_confirmed':False})
            if len(calls)==3:return httpx.Response(200,json={'all_acknowledged':True,'cleanup_confirmed':False})
            return httpx.Response(200,json={'all_acknowledged':True,'cleanup_confirmed':True})
        real=httpx.AsyncClient
        env['httpx']=NS(AsyncClient=lambda **kw:real(transport=httpx.MockTransport(handler),**kw),HTTPError=httpx.HTTPError)
        await asyncio.wait_for(w._finish_group_discard_cleanup(7,['a']),5)
        assert len(calls)==4 and not w._discarding_task_ids
    asyncio.run(run())

def test_duplicate_discard_does_not_duplicate_cleanup():
    async def run():
        _,w=worker_module();gate=asyncio.Event()
        async def cleanup(*a):await gate.wait()
        w._finish_group_discard_cleanup=AsyncMock(side_effect=cleanup)
        a=NS(group_id=9,parent_task_id='parent',submitted_count=8,slots={0:None,1:None,2:None,3:None})
        w._start_group_discard_cleanup(a);w._start_group_discard_cleanup(a)
        await asyncio.sleep(0);assert len(w._discarding_task_ids)==4
        w._finish_group_discard_cleanup.assert_awaited_once();gate.set();await w._discard_cleanup_jobs[9]
    asyncio.run(run())

def test_vime_drain_does_not_wait_for_discard_resource_reservations():
    _,w=worker_module();w._discarding_task_ids={'still-cleaning'}
    w._policy_update_draining=True;w._policy_update_drain_started_at=time.monotonic();w._policy_update_drain_complete=__import__('threading').Event();w._metrics={}
    w._maybe_mark_policy_update_drain_complete({}, {}, set())
    assert w._policy_update_drain_complete.is_set()
    assert w._session_pool_admission_count({},set())==1


def test_rejected_group_is_not_admitted_for_more_units():
    _, w = worker_module()
    rejected = NS(group_id=1, rejected_reason="group cannot reach acceptance", partial=True)
    accepted = NS(group_id=2, rejected_reason=None, partial=True)
    assert w._current_partial_group({1: rejected, 2: accepted}) is accepted
    assert w._current_partial_group({1: rejected}) is None


def test_cancel_accepted_releases_capacity_before_cleanup_confirmation():
    async def run():
        env, w = worker_module()
        w._discarding_task_ids = {"a"}
        calls = []
        async def handler(req):
            calls.append(req)
            if len(calls) == 1:
                assert w._discarding_task_ids == {"a"}
                return httpx.Response(409, json={"cancel_accepted": True, "all_acknowledged": False, "cleanup_confirmed": False})
            assert not w._discarding_task_ids
            return httpx.Response(200, json={"cancel_accepted": True, "all_acknowledged": True, "cleanup_confirmed": True})
        real = httpx.AsyncClient
        env["httpx"] = NS(AsyncClient=lambda **kw: real(transport=httpx.MockTransport(handler), **kw), HTTPError=httpx.HTTPError)
        await asyncio.wait_for(w._finish_group_discard_cleanup(7, ["a"]), 5)
        assert len(calls) == 2 and not w._discarding_task_ids
    asyncio.run(run())

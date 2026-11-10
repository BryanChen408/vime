"""Old-policy detach while a partially collected group is being discarded."""
import asyncio
import threading
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock

import pytest
from test_polar_group_discard import worker_module


@pytest.mark.parametrize('order', ['discard_first', 'cutoff_first', 'same_loop_turn'])
@pytest.mark.parametrize('completed', [0, 4, 5])
def test_partial_group_never_crosses_policy_cutoff(order, completed):
    async def run():
        env, worker = worker_module()
        env['_policy_transition_enabled'] = lambda args: True
        worker.args = NS()
        worker._policy_cutoff_requested = 1
        worker._policy_cutoff_applied = 0
        worker._policy_cutoff_complete = threading.Event()
        worker._record_session_pool_counts = Mock()
        worker._policy_update_draining = True
        worker._policy_update_drain_started_at = None
        worker._policy_update_drain_complete = threading.Event()
        worker._metrics = {}
        worker._ready_groups = {
            8: NS(completed=NS(policy_version=0, session_count=8)),
            9: NS(completed=NS(policy_version=1, session_count=8)),
        }
        worker._ready_group_count = 2
        gate = asyncio.Event()
        worker._finish_group_discard_cleanup = AsyncMock(side_effect=lambda *args: None)

        async def slow_cleanup(*args):
            await gate.wait()
        worker._finish_group_discard_cleanup.side_effect = slow_cleanup
        accumulator = NS(group_id=7, policy_version=0, group_size=8, partial=False,
                         rejected_reason=None, parent_task_id='task', submitted_count=8,
                         slots={i: None for i in range(completed)})
        old = asyncio.create_task(asyncio.Event().wait())
        await asyncio.sleep(0)
        active = {old: NS(task_id='old-task', policy_version=0)}
        pending, polls, groups = {'old-task'}, {'old-task': 0}, {7: accumulator}

        def discard():
            # The collector cannot process a group after cutoff removed it.
            if 7 not in groups:
                return
            worker._drop_session_pool_group(accumulator, 'test discard', category_metric='dropped')
            worker._start_group_discard_cleanup(accumulator)

        try:
            if order != 'cutoff_first':
                discard()
                if order == 'discard_first':
                    await asyncio.sleep(0)
            await worker._apply_pending_session_pool_policy_cutoff(active, pending, polls, groups)
            if order == 'cutoff_first':
                discard()
            assert old.cancelled() and not active and not pending and not groups
            assert set(worker._ready_groups) == {9}
            assert worker._policy_cutoff_complete.is_set()
            if order != 'cutoff_first':
                assert len(worker._discarding_task_ids) == 8 - completed
                # A callback after discard cannot replace the dropped marker with samples.
                worker._mark_group_ready(NS(group_id=7, samples=['late']))
                assert 7 not in worker._ready_groups
            else:
                assert not worker._discarding_task_ids
            worker._maybe_mark_policy_update_drain_complete({}, {}, set())
            assert worker._policy_update_drain_complete.is_set()
            expected_reserved = 0 if order == 'cutoff_first' else 8 - completed
            assert worker._session_pool_admission_count({}, set()) == expected_reserved
        finally:
            gate.set()
            await asyncio.gather(old, *worker._discard_cleanup_jobs.values(), return_exceptions=True)

    asyncio.run(run())

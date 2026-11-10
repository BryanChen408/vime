"""0.28 wire adaptation with the existing trainer and receiver lifecycle."""
import json
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from vime.backends.vllm_utils import vllm_engine as engine
from vime.backends.vllm_utils import colocate_worker as worker

NUM_GPUS = 0


@pytest.mark.parametrize('checkpoint', [True, False])
def test_028_start_keeps_checkpoint_argument(vllm_engine, monkeypatch, checkpoint):
    monkeypatch.setattr(engine, '_uses_vllm028_weight_api', lambda: True)
    calls = []
    monkeypatch.setattr(vllm_engine, '_make_request', lambda *a, **k: calls.append((a, k)))
    vllm_engine._weight_version = 'old'
    vllm_engine.start_weight_update(is_checkpoint_format=checkpoint)
    vllm_engine.finish_weight_update()
    assert calls == [
        (('collective_rpc', {'method': 'vime_start_weight_update', 'kwargs': {'is_checkpoint_format': checkpoint}}), {}),
        (('collective_rpc', {'method': 'vime_finish_weight_update', 'kwargs': {}}), {}),
    ]
    assert vllm_engine._weight_version == 'old'
    assert not hasattr(vllm_engine, '_pending_weight_version')
    assert not hasattr(vllm_engine, '_resume_pending')


@pytest.mark.parametrize('as_json', [False, True])
@pytest.mark.parametrize('colocate', [False, True])
def test_028_translates_nz_without_disabling_shared_expert(vllm_args, monkeypatch, as_json, colocate):
    import vime.backends.vllm_utils.arguments as arguments
    monkeypatch.setattr(arguments, '_VLLM_CLI_ACTION_TABLE_CACHE', {})
    monkeypatch.setattr(engine, '_uses_vllm028_weight_api', lambda: True)
    monkeypatch.setattr(engine, 'is_npu', lambda: True)
    monkeypatch.setenv('VLLM_ASCEND_ENABLE_NZ', '0')
    vllm_args.colocate = colocate
    cfg = {'multistream_overlap_shared_expert': True, 'keep_existing': 'yes'}
    vllm_args.vllm_additional_config = json.dumps(cfg) if as_json else cfg
    server_args = engine._compute_server_args(vllm_args, rank=0, dist_init_addr=None, host='127.0.0.1', port=8000)
    cmd, _ = engine.build_vllm_cmd_and_env(server_args)
    assert json.loads(cmd[cmd.index('--weight-transfer-config')+1])['backend'] == ('npu_ipc' if colocate else 'nccl')
    assert json.loads(cmd[cmd.index('--additional-config')+1]) == {**cfg, 'weight_nz_mode': 0}
    assert '--language-model-only' not in cmd
    assert cmd[cmd.index('--worker-extension-cls')+1] == 'vime.backends.vllm_utils.colocate_worker.vLLMColocateWorkerExtension'


@pytest.mark.parametrize('checkpoint', [True, False])
def test_receiver_preserves_checkpoint_and_direct_lifecycle(monkeypatch, checkpoint):
    import vllm.config as config
    import vllm.model_executor.model_loader.reload as reload
    events = []
    monkeypatch.setattr(config, 'set_current_vllm_config', lambda *a: nullcontext())
    monkeypatch.setattr(worker, '_capture_vllm_param_attrs', lambda m: events.append('capture'))
    monkeypatch.setattr(worker, '_restore_vllm_param_attrs', lambda m: events.append('restore'))
    monkeypatch.setattr(reload, 'initialize_layerwise_reload', lambda m: events.append('initialize'))
    monkeypatch.setattr(reload, 'finalize_layerwise_reload', lambda m, c: events.append('finalize'))
    shared = SimpleNamespace(multistream_overlap_shared_expert=True,
                             _validate_shared_expert_consistency=lambda: events.append('shared_check'))
    instance = SimpleNamespace(_weight_update_active=False, device='cpu', vllm_config=object(), model_config=object(),
        model_runner=SimpleNamespace(model=SimpleNamespace(modules=lambda: [shared])),
        _check_weight_transfer_engine=Mock(), _check_nz_disabled=Mock())
    cls = worker.vLLMColocateWorkerExtension
    with pytest.raises(RuntimeError):
        cls.vime_finish_weight_update(instance)
    cls.vime_start_weight_update(instance, checkpoint)
    assert instance._weight_update_active and instance._is_checkpoint_format == checkpoint
    with pytest.raises(RuntimeError):
        cls.vime_start_weight_update(instance, checkpoint)
    cls.vime_finish_weight_update(instance)
    assert not instance._weight_update_active and instance._is_checkpoint_format
    assert events == ['capture', 'restore'] + (['initialize', 'finalize', 'shared_check'] if checkpoint else [])


def test_finish_failure_does_not_reset_existing_session_state(monkeypatch):
    import vllm.config as config
    import vllm.model_executor.model_loader.reload as reload
    monkeypatch.setattr(config, 'set_current_vllm_config', lambda *a: nullcontext())
    monkeypatch.setattr(reload, 'finalize_layerwise_reload', Mock(side_effect=RuntimeError('load failed')))
    instance = SimpleNamespace(_weight_update_active=True, _is_checkpoint_format=True, device='cpu',
        vllm_config=object(), model_config=object(), model_runner=SimpleNamespace(model=object()),
        _check_weight_transfer_engine=Mock())
    with pytest.raises(RuntimeError, match='load failed'):
        worker.vLLMColocateWorkerExtension.vime_finish_weight_update(instance)
    assert instance._weight_update_active and instance._is_checkpoint_format

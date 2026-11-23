"""CPU lifecycle tests for frozen DSpark; no Ray/NPU service is started."""
from contextlib import contextmanager
from types import SimpleNamespace, ModuleType
import ast
import copy
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
from vime.backends.vllm_utils import dspark_sleep as mod

ROOT = Path(__file__).resolve().parents[1]


class Tensor:
    device = SimpleNamespace(type="npu")
    def __init__(self, ptr): self.ptr = ptr
    def numel(self): return 1
    def untyped_storage(self): return self
    def data_ptr(self): return self.ptr


class Model:
    def __init__(self, **tensors): self.tensors = tensors
    def parameters(self): return self.tensors.values()
    def buffers(self): return []
    def named_parameters(self): return self.tensors.items()
    def named_buffers(self): return []


@pytest.fixture
def env(monkeypatch):
    events = []
    class Allocator:
        default_tag = "default"
        def __init__(self):
            self.current_tag = "default"
            self.pointer_to_data = {}
            self.allocator_and_pools = {}
        def python_malloc_callback(self, handle): pass
        def python_free_callback(self, ptr): pass
        @staticmethod
        def get_instance(): return allocator
        @contextmanager
        def use_memory_pool(self, tag):
            old = self.current_tag
            self.current_tag = tag
            self.allocator_and_pools[tag] = (object(), object())
            try: yield
            finally: self.current_tag = old
        def alloc(self, value):
            ptr = 1000 + len(self.pointer_to_data) * 100
            self.pointer_to_data[ptr] = SimpleNamespace(tag=self.current_tag, handle=(0, 16, ptr, 0),
                                                       value=value, cpu_backup_tensor=None, mapped=True)
            return Tensor(ptr)
        def get_current_usage(self): return sum(d.handle[1] for d in self.pointer_to_data.values())
        def sleep(self, offload_tags=None):
            tags = (self.default_tag,) if offload_tags is None else offload_tags
            events.append(("sleep", tags))
            for d in self.pointer_to_data.values():
                d.cpu_backup_tensor = copy.deepcopy(d.value) if d.tag in tags else None
                d.value = None
                d.mapped = False
        def wake_up(self, tags=None):
            events.append(("wake", tags))
            for d in self.pointer_to_data.values():
                if tags is None or d.tag in tags:
                    d.mapped = True
                    d.value = d.cpu_backup_tensor
                    d.cpu_backup_tensor = None
    allocator = Allocator()
    config = SimpleNamespace(speculative_config=SimpleNamespace(method="dspark"),
                             model_config=SimpleNamespace(enable_sleep_mode=True))
    class Drafter:
        def __init__(self, vllm_config):
            self.vllm_config = vllm_config
            self.scratch = allocator.alloc("scratch")
        def load_model(self, target):
            self.model = Model(own=allocator.alloc("frozen"), shared=target.tensors["weight"])
        def propose(self):
            if not hasattr(self, "lazy"): self.lazy = allocator.alloc("lazy workspace")
        dummy_run = propose
        initialize_attn_backend = propose
        set_inputs_first_pass = propose
        set_per_group_attn_metadata = propose
    class Worker:
        def prepare_kv_cache_for_sleep(self):
            events.append(("kv_dma_drained", None))
        def sleep(self, level=1): allocator.sleep(offload_tags=("weights",) if level == 1 else ())
        def wake_up(self, tags=None): return allocator.wake_up(tags=tags)
    for name, attr, value in [
        ("vllm_ascend.device_allocator.camem", "CaMemAllocator", Allocator),
        ("vllm_ascend.spec_decode.dspark_proposer", "AscendDSparkProposer", Drafter),
    ]:
        module = ModuleType(name);setattr(module, attr, value);monkeypatch.setitem(sys.modules, name, module)
    @contextmanager
    def reuse(_): yield
    monkeypatch.setattr(mod.torch, "npu", SimpleNamespace(memory=SimpleNamespace(use_mem_pool=reuse)), raising=False)
    config_module = ModuleType("vllm_ascend.ascend_config")
    config_module.get_ascend_config = lambda: SimpleNamespace(rl_config=SimpleNamespace(enabled=False, sleep_mode_extra_cleanup=False))
    monkeypatch.setitem(sys.modules, "vllm_ascend.ascend_config", config_module)
    def clear_draft_graphs(worker):
        events.append(("graphs_free", None))
        return [("FULL", "draft")]
    def restore_draft_graphs(worker, descriptors):
        if descriptors:
            events.append(("graphs_capture", ["kv_cache"]))
    monkeypatch.setattr(mod, "_clear_draft_graphs", clear_draft_graphs)
    monkeypatch.setattr(mod, "_restore_draft_graphs", restore_draft_graphs)
    mod.install_dspark_sleep_patches(Worker)
    return SimpleNamespace(allocator=allocator, config=config, Drafter=Drafter, Worker=Worker, events=events)


def build(env):
    a = env.allocator
    drafter = env.Drafter(env.config)
    with a.use_memory_pool("weights"):
        target = Model(weight=a.alloc("target-v0"))
        drafter.load_model(target)
    with a.use_memory_pool("kv_cache"): kv = a.alloc("old KV")
    worker = env.Worker();worker.vllm_config = env.config
    worker.model_runner = SimpleNamespace(drafter=drafter, model=target, use_aclgraph=True)
    worker.sleep_wakeup_manager = SimpleNamespace(acl_graph=SimpleNamespace(
        sleep=lambda: env.events.append(("graphs_free", None)),
        wakeup=lambda tags: env.events.append(("graphs_capture", tags))))
    return worker, drafter, target, kv


def test_repeated_cycles_preserve_frozen_draft_and_release_all_device_pools(env):
    worker, draft, target, kv = build(env)
    a = env.allocator
    draft.propose()
    workspace_pool = a.allocator_and_pools[mod.WORKSPACE]
    for version in range(1, 4):
        worker.sleep(level=2)
        assert all(not d.mapped for d in a.pointer_to_data.values())
        assert a.pointer_to_data[target.tensors["weight"].ptr].cpu_backup_tensor is None
        assert a.pointer_to_data[draft.model.tensors["own"].ptr].cpu_backup_tensor == "frozen"
        a.wake_up(tags=["weights"])
        assert not a.pointer_to_data[kv.ptr].mapped
        a.pointer_to_data[target.tensors["weight"].ptr].value = f"target-v{version}"
        a.wake_up(tags=["kv_cache"])
        assert a.pointer_to_data[draft.model.tensors["own"].ptr].value == "frozen"
        assert a.pointer_to_data[draft.model.tensors["shared"].ptr].value == f"target-v{version}"
        draft.propose()
        assert a.allocator_and_pools[mod.WORKSPACE] is workspace_pool


@pytest.mark.parametrize("tags", [None, ["kv_cache"], ["weights", "kv_cache"]])
def test_kv_cannot_wake_before_weights(env, tags):
    worker, *_ = build(env);worker.sleep(level=2)
    with pytest.raises(RuntimeError): env.allocator.wake_up(tags=tags)
    assert all(not d.mapped for d in env.allocator.pointer_to_data.values())


def test_repeated_sleep_does_not_read_unmapped_buffers(env):
    worker, *_ = build(env);worker.sleep(level=2);worker.sleep(level=2)
    assert len([e for e in env.events if e[0] == "sleep"]) == 1


def test_offload_drains_before_draft_graphs_and_weights_are_released(env):
    worker, *_ = build(env)
    worker.sleep(level=2)
    names = [name for name, _ in env.events]
    assert names.index("kv_dma_drained") < names.index("graphs_free") < names.index("sleep")


def test_failed_offload_drain_keeps_draft_graphs_and_pools_alive(env):
    worker, *_ = build(env)
    def fail():
        raise RuntimeError("KV DMA failed")
    worker.prepare_kv_cache_for_sleep = fail
    with pytest.raises(RuntimeError, match="KV DMA failed"):
        worker.sleep(level=2)
    assert all(data.mapped for data in env.allocator.pointer_to_data.values())
    assert not any(name in ("graphs_free", "sleep") for name, _ in env.events)


def test_unknown_draft_storage_fails_before_sleep(env):
    worker, draft, *_ = build(env);draft.model.tensors["bad"] = Tensor(999999)
    with pytest.raises(RuntimeError, match="outside CPU-offloaded"): worker.sleep(level=2)
    assert all(d.mapped for d in env.allocator.pointer_to_data.values())


def test_no_draft_keeps_original_allocator_semantics(env):
    a = env.allocator
    with a.use_memory_pool("weights"): a.alloc("target")
    a.sleep(offload_tags=());a.wake_up(tags=None)
    assert env.events == [("sleep", ()), ("wake", None)]


def test_scope_restored_after_exception(env):
    a = env.allocator
    with pytest.raises(ValueError):
        with mod._pool(a, mod.WORKSPACE): raise ValueError()
    assert a.current_tag == "default"


@pytest.mark.parametrize("configured", [False, True])
def test_launcher_preserves_baseline_engine_settings(tmp_path, configured):
    script = (ROOT / "scripts/run-qwen36-35b-polar-multi-pd.sh").read_text()
    block = script.split('# Frozen DSpark is inference-only;', 1)[1].split('# 权重更新时', 1)[0]
    block = '\n'.join(block.splitlines()[1:])
    (tmp_path / 'config.json').write_text('{}')
    (tmp_path / 'model.safetensors').touch()
    keys = ['FEAT_ASYNC_SCHED', 'FEAT_MULTISTREAM_SHARED_EXPERT', 'VLLM_MAX_NUM_SEQS',
            'VLLM_COMPILATION_CONFIG', 'ENABLE_MEGAKERNEL', 'VLLM_USE_V2_MODEL_RUNNER',
            'VLLM_ASCEND_ENABLE_FUSED_MC2']
    values = ['0', '1', '96', '{"cudagraph_mode":"FULL_DECODE_ONLY"}', '1', '0', '1']
    env = {k: v for k, v in os.environ.items() if k not in keys}
    env.update(FEAT_DSPARK='1', FEAT_MTP='0', FEAT_PD_DISAGG='0',
               DSPARK_MODEL=str(tmp_path), DSPARK_NUM_TOKENS='8')
    if configured:
        env.update(zip(keys, values))
    prints = '\nprintf "%s\n" "$VLLM_SPEC_CONFIG"\n'
    prints += '\n'.join('printf "%s\n" "${' + k + '-UNSET}"' for k in keys)
    output = subprocess.check_output(['bash', '-ec', block + prints], env=env, text=True).splitlines()
    assert json.loads(output[0])['model'] == str(tmp_path)
    assert output[1:] == (values if configured else ['UNSET'] * len(keys))


def test_graph_recapture_happens_only_after_weights_and_kv(env):
    worker, *_ = build(env)
    worker.sleep(level=2)
    worker.wake_up(tags=["weights"])
    assert not any(e[0] == "graphs_capture" for e in env.events)
    worker._weight_update_active = True
    with pytest.raises(RuntimeError, match="Finish target weight update"):
        worker.wake_up(tags=["kv_cache"])
    worker._weight_update_active = False
    worker.wake_up(tags=["kv_cache"])
    assert [e[0] for e in env.events] == ["kv_dma_drained", "graphs_free", "sleep", "wake", "wake", "graphs_capture"]


def test_shared_storage_view_is_not_backed_up_as_frozen_draft(env):
    worker, draft, target, _ = build(env)
    ptr = target.tensors["weight"].ptr
    draft.model.tensors["shared"] = Tensor(ptr)
    worker.sleep(level=2)
    assert env.allocator.pointer_to_data[ptr].cpu_backup_tensor is None


@pytest.mark.parametrize("other_pool", [False, True])
def test_original_worker_load_guard_allows_only_draft_workspace(env, other_pool):
    source = (ROOT.parent / "vllm-ascend/vllm_ascend/worker/worker.py").read_text()
    tree = ast.parse(source)
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "load_model")
    fn.body = fn.body[:1]
    scope = {"CaMemAllocator": type(env.allocator)}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "worker_load_guard", "exec"), scope)
    env.Drafter(env.config)
    if other_pool:
        with env.allocator.use_memory_pool("weights"): env.allocator.alloc("other model")
        with pytest.raises(AssertionError): scope["load_model"](SimpleNamespace(vllm_config=env.config))
    else:
        scope["load_model"](SimpleNamespace(vllm_config=env.config))


def test_patch_installation_is_idempotent(env):
    before = (env.Worker.sleep, env.Worker.wake_up, env.Drafter.propose)
    mod.install_dspark_sleep_patches(env.Worker)
    assert before == (env.Worker.sleep, env.Worker.wake_up, env.Drafter.propose)


def test_reused_pool_keeps_borrowed_c_callbacks_alive(env):
    import gc
    import weakref
    allocator = env.allocator
    with mod._pool(allocator, mod.WORKSPACE):
        malloc = weakref.ref(allocator.python_malloc_callback)
        free = weakref.ref(allocator.python_free_callback)
    gc.collect()
    with mod._pool(allocator, mod.WORKSPACE):
        assert malloc() is allocator.python_malloc_callback
        assert free() is allocator.python_free_callback


def test_graph_execution_does_not_nest_a_memory_pool(env, monkeypatch):
    drafter = env.Drafter(env.config)
    drafter.use_cuda_graph = True
    @contextmanager
    def forbidden(*args):
        raise AssertionError("graph capture cannot nest use_mem_pool")
        yield
    monkeypatch.setattr(mod, "_pool", forbidden)
    drafter.propose()
    drafter.dummy_run()


def test_small_draft_tensor_sharing_main_allocation_is_backed_up(env):
    allocator = env.allocator
    with allocator.use_memory_pool("weights"):
        main = allocator.alloc("shared allocation")
    own = Tensor(main.ptr + 8)
    target = Model(weight=main)
    draft = SimpleNamespace(model=Model(shared=main, independent=own))
    with pytest.raises(RuntimeError, match="outside CPU-offloaded"):
        mod._check_draft_tensors(draft, target, allocator)
    claimed = mod._check_draft_tensors(draft, target, allocator, claim_shared_blocks=True)
    assert claimed == 16
    assert allocator.pointer_to_data[main.ptr].tag == mod.WEIGHTS
    assert mod._check_draft_tensors(draft, target, allocator) == 0


def test_draft_cleanup_preserves_target_graphs_and_metadata(monkeypatch):
    calls = []
    class Wrapper:
        def __init__(self, key):
            self.concrete_aclgraph_entries = {key: object()}
            self.first_run_finished = True
    target, draft = Wrapper("target"), Wrapper("draft")
    target_entries = dict(target.concrete_aclgraph_entries)
    target_params, draft_params, prefill_params = object(), object(), object()
    graphs = SimpleNamespace(ACLGraphWrapper=Wrapper, _graph_params=target_params,
                             _draft_graph_params=draft_params, _draft_graph_prefill_params=prefill_params)
    compilation = ModuleType("vllm_ascend.compilation")
    compilation.acl_graph = graphs
    monkeypatch.setitem(sys.modules, "vllm_ascend.compilation", compilation)
    cleanup = ModuleType("vllm_ascend.device_allocator.sleep_mem_optimized")
    cleanup.AclGraphSleepWakeupManager = SimpleNamespace(
        clear_attention_workspaces=lambda p: calls.append(("workspaces", p)),
        reset_graph_params=lambda p: calls.append(("params", p)))
    monkeypatch.setitem(sys.modules, cleanup.__name__, cleanup)
    desc = SimpleNamespace(num_tokens=36, num_reqs=4)
    drafter = SimpleNamespace(use_cuda_graph=True, _runnable=draft,
                             build_draft_graph_descriptor=lambda mode, target: (mode, "draft"))
    runner = SimpleNamespace(drafter=drafter, cudagraph_dispatcher=SimpleNamespace(
        get_capture_descs=lambda: [("FULL", [desc])]))
    assert mod._clear_draft_graphs(SimpleNamespace(model_runner=runner)) == [("FULL", desc)]
    assert draft.concrete_aclgraph_entries == {}
    assert not draft.first_run_finished
    assert target.concrete_aclgraph_entries == target_entries
    assert target.first_run_finished
    assert calls == [("workspaces", draft_params), ("params", draft_params),
                     ("workspaces", prefill_params), ("params", prefill_params)]


@pytest.mark.parametrize("fails", [False, True])
def test_restore_only_invokes_drafter_and_restores_capture_guard(monkeypatch, fails):
    from contextlib import nullcontext
    calls = []
    monitor = SimpleNamespace(cudagraph_capturing_enabled=False)
    monitor.set_cudagraph_capturing_enabled = lambda value: setattr(monitor, "cudagraph_capturing_enabled", value)
    compilation = ModuleType("vllm.compilation")
    compilation.monitor = monitor
    monkeypatch.setitem(sys.modules, "vllm.compilation", compilation)
    for name, member in [("vllm.config", "set_current_vllm_config"),
                         ("vllm.distributed.parallel_state", "graph_capture"),
                         ("vllm_ascend.worker.model_runner_v1", "_torch_cuda_wrapper")]:
        module = ModuleType(name)
        setattr(module, member, lambda *a, **kw: nullcontext())
        if member == "_torch_cuda_wrapper":
            module.graph_capture = lambda **kw: nullcontext()
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(mod.torch, "npu", SimpleNamespace(synchronize=lambda: None), raising=False)
    def dummy(**kw):
        assert monitor.cudagraph_capturing_enabled
        calls.append(kw)
        if fails:
            raise RuntimeError("capture failed")
    def forbidden():
        raise AssertionError("must not recapture target model")
    worker = SimpleNamespace(vllm_config=object(), device="npu:0", model_runner=SimpleNamespace(
        drafter=SimpleNamespace(dummy_run=dummy), capture_model=forbidden))
    desc = SimpleNamespace(num_tokens=36, num_reqs=4)
    if fails:
        with pytest.raises(RuntimeError, match="capture failed"):
            mod._restore_draft_graphs(worker, [("FULL", desc)])
    else:
        mod._restore_draft_graphs(worker, [("FULL", desc)])
    assert len(calls) == 1
    assert not monitor.cudagraph_capturing_enabled


def test_launcher_rejects_v2_without_silently_switching_runner():
    script = (ROOT / "scripts/run-qwen36-35b-polar-multi-pd.sh").read_text()
    block = script.split('# Frozen DSpark is inference-only;', 1)[1].split('MTP_ARGS=()', 1)[0]
    block = '\n'.join(block.splitlines()[1:])
    result = subprocess.run(['bash', '-ec', block], capture_output=True, text=True,
                            env={**os.environ, 'FEAT_DSPARK': '1', 'VLLM_USE_V2_MODEL_RUNNER': '1'})
    assert result.returncode == 1
    assert 'refusing to change the model runner' in result.stderr


@pytest.mark.parametrize("spec_enabled", [False, True])
def test_final_train_argv_preserves_json_and_spaces(tmp_path, spec_enabled):
    script = (ROOT / "scripts/run-qwen36-35b-polar-multi-pd.sh").read_text()
    command = script.split('         python3 "${TRAIN_ENTRY}"', 1)[1].split('2>&1 | tee', 1)[0]
    command = 'python3 "${TRAIN_ENTRY}"' + command
    command = command.rstrip().removesuffix('\\').rstrip()
    config = {"method": "dspark", "model": str(tmp_path / "draft weights [v1]"),
              "num_speculative_tokens": 8, "enforce_eager": False}
    setup = """
set -e
TRAIN_ENTRY=train.py
EXTRA_ARGS=() TOPO_ARGS=() MODEL_ARGS=() ROLLOUT_ARGS=() POLAR_ARGS=()
OPTIMIZER_ARGS=() GRPO_ARGS=() MTP_ARGS=() PERF_ARGS=() MISC_ARGS=() CKPT_ARGS=()
VLLM_ARGS=(--vllm-compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}'
           --vllm-additional-config '{"multistream_overlap_shared_expert": true}')
if [ "$SPEC_ENABLED" = 1 ]; then
    VLLM_ARGS+=(--vllm-speculative-config "$SPEC_CONFIG")
fi
python3() { printf '%s\\0' "$@"; }
"""
    raw = subprocess.check_output(['bash', '-ec', setup + command], env={
        **os.environ, 'SPEC_ENABLED': str(int(spec_enabled)), 'SPEC_CONFIG': json.dumps(config)})
    argv = raw.decode().rstrip('\0').split('\0')
    assert argv[0] == 'train.py'
    assert json.loads(argv[argv.index('--vllm-compilation-config') + 1]) == {"cudagraph_mode": "FULL_DECODE_ONLY"}
    assert json.loads(argv[argv.index('--vllm-additional-config') + 1]) == {"multistream_overlap_shared_expert": True}
    if spec_enabled:
        assert len(argv) == 7
        assert json.loads(argv[argv.index('--vllm-speculative-config') + 1]) == config
    else:
        assert len(argv) == 5

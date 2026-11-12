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


def test_launcher_draft_config_and_capture_sizes(tmp_path):
    script = (ROOT / "scripts/run-qwen36-35b-polar-multi-pd.sh").read_text()
    block = script.split('# Frozen DSpark is inference-only;', 1)[1].split('MTP_ARGS=()', 1)[0]
    block = '\n'.join(block.splitlines()[1:])
    (tmp_path / 'config.json').write_text('{}');(tmp_path / 'model.safetensors').touch()
    output = subprocess.check_output(['bash', '-ec', block + '\nprintf "%s\n%s\n%s\n" "$VLLM_SPEC_CONFIG" "$VLLM_COMPILATION_CONFIG" "$FEAT_MULTISTREAM_SHARED_EXPERT"'],
        env={**os.environ, 'FEAT_DSPARK': '1', 'FEAT_MTP': '0', 'DSPARK_MODEL': str(tmp_path),
             'DSPARK_NUM_TOKENS': '8', 'VLLM_MAX_NUM_SEQS': '4'}, text=True).splitlines()
    assert json.loads(output[0])['model'] == str(tmp_path)
    graph = json.loads(output[1]);assert graph['max_cudagraph_capture_size'] == 40
    assert 36 in graph['cudagraph_capture_sizes']
    assert output[2] == '0'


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
    assert [e[0] for e in env.events] == ["graphs_free", "sleep", "wake", "wake", "graphs_capture"]


def test_shared_storage_view_is_not_backed_up_as_frozen_draft(env):
    worker, draft, target, _ = build(env)
    ptr = target.tensors["weight"].ptr
    draft.model.tensors["shared"] = Tensor(ptr)
    worker.sleep(level=2)
    assert env.allocator.pointer_to_data[ptr].cpu_backup_tensor is None


@pytest.mark.parametrize("other_pool", [False, True])
def test_original_worker_load_guard_allows_only_draft_workspace(env, other_pool):
    source = Path("/workspace/vllm-ascend/vllm_ascend/worker/worker.py").read_text()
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

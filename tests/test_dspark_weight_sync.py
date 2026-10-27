"""CPU protocol/receiver tests: real parameter writes, fake IPC/HTTP transport."""

import ast
import base64
import copy
import logging
import sys
import types
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import cloudpickle
import pytest
import torch
from torch import nn

from vime.backends.megatron_utils.dspark.common import DSparkConfig
from vime.backends.megatron_utils.dspark.export import export_dspark_model_weights
from vime.backends.megatron_utils.dspark.modeling import DSparkModel
from vime.backends.vllm_utils.dspark_weight_update import DSparkEngineWeightSyncMixin, DSparkWeightUpdateWorkerMixin
from vime.utils.misc import chunk_named_params_by_size

NUM_GPUS = 0
pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[1]


class Draft(DSparkModel):
    def load_weights(self, weights):
        loaded = set()
        with torch.no_grad():
            for name, tensor in weights:
                self.get_parameter(name).copy_(tensor)
                loaded.add(name)
        return loaded


class Transfer:
    def __init__(self):
        self.pending = None

    def parse_update_info(self, info):
        return info

    def receive_weights(self, info, load_weights):
        load_weights(self.pending)


class Worker(DSparkWeightUpdateWorkerMixin):
    def __init__(self, draft):
        self.model_runner = SimpleNamespace(model=nn.Linear(4, 4, bias=False), drafter=SimpleNamespace(model=draft))
        self.vllm_config = SimpleNamespace(speculative_config=SimpleNamespace(method="dspark"))
        self.weight_transfer_engine = Transfer()
        self.device = torch.device("cpu")
        self._weight_update_active = False


@pytest.fixture(autouse=True)
def dependencies(monkeypatch):
    config = types.ModuleType("vllm.config")
    config.set_current_vllm_config = lambda config: nullcontext()
    monkeypatch.setitem(sys.modules, "vllm.config", config)
    utils = types.ModuleType("megatron.core.utils")
    utils.unwrap_model = lambda model: model
    monkeypatch.setitem(sys.modules, "megatron.core.utils", utils)


@pytest.fixture
def draft_config():
    return DSparkConfig(
        block_size=2,
        num_draft_layers=1,
        target_layer_ids=(0,),
        mask_token_id=6,
        num_anchors=3,
        markov_rank=2,
        hidden_size=4,
        vocab_size=8,
        org_vocab_size=8,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=2,
        intermediate_size=8,
    )


def manifest(weights):
    return [
        {"name": name, "shape": list(t.shape), "dtype": str(t.dtype).removeprefix("torch.")} for name, t in weights
    ]


def metadata(weights):
    return {
        "names": [n for n, _ in weights],
        "shapes": [list(t.shape) for _, t in weights],
        "dtype_names": [str(t.dtype).removeprefix("torch.") for _, t in weights],
    }


def receive(worker, weights):
    worker.weight_transfer_engine.pending = weights
    return worker.vime_dspark_update_weights(metadata(weights))


def test_receiver_updates_actual_draft_and_preserves_policy(draft_config):
    torch.manual_seed(9)
    worker = Worker(Draft(draft_config))
    source = Draft(draft_config)
    policy_before = copy.deepcopy(worker.model_runner.model.state_dict())
    input_ids = torch.tensor([[1, 2, 3, 4]])
    hidden = torch.randn(1, 4, 4)
    mask = torch.ones_like(input_ids)
    before = worker.model_runner.drafter.model(input_ids, hidden, mask).draft_logits.detach()
    weights = [(name, p.detach().clone()) for name, p in source.named_parameters()]
    worker.vime_dspark_start_weight_update(manifest(weights), "3")
    for chunk in chunk_named_params_by_size(weights, chunk_size=128):
        receive(worker, chunk)
        # Receiver must own its data after the source bucket is reused.
        for _, t in chunk:
            t.zero_()
    result = worker.vime_dspark_finish_weight_update()
    assert result["weight_version"] == "3"
    for name, parameter in worker.model_runner.drafter.model.named_parameters():
        torch.testing.assert_close(parameter, source.get_parameter(name), rtol=0, atol=0)
    for name, tensor in worker.model_runner.model.state_dict().items():
        torch.testing.assert_close(tensor, policy_before[name], rtol=0, atol=0)
    after = worker.model_runner.drafter.model(input_ids, hidden, mask).draft_logits.detach()
    assert not torch.equal(before, after)
    torch.testing.assert_close(after, source(input_ids, hidden, mask).draft_logits)


@pytest.mark.parametrize("fault", ["shape", "dtype", "unknown", "duplicate", "missing"])
def test_receiver_rejects_bad_or_incomplete_reload(draft_config, fault):
    worker = Worker(Draft(draft_config))
    weights = [(name, p.detach().clone()) for name, p in worker.model_runner.drafter.model.named_parameters()]
    worker.vime_dspark_start_weight_update(manifest(weights), "4")
    if fault == "missing":
        receive(worker, weights[:1])
        with pytest.raises(RuntimeError, match="missing"):
            worker.vime_dspark_finish_weight_update()
    else:
        name, tensor = weights[0]
        bad = [(name, tensor)]
        if fault == "shape":
            bad = [(name, tensor[:1])]
        elif fault == "dtype":
            bad = [(name, tensor.double())]
        elif fault == "unknown":
            bad = [("policy.weight", tensor)]
        else:
            receive(worker, bad)
        with pytest.raises(ValueError):
            receive(worker, bad)
    with pytest.raises(RuntimeError, match="healthy"):
        worker.vime_dspark_finish_weight_update()
    worker.vime_dspark_abort_weight_update()
    assert not worker._weight_update_active


def test_preflight_rejects_missing_or_aliased_inference_model(draft_config):
    worker = Worker(Draft(draft_config))
    worker.model_runner.drafter.model = None
    with pytest.raises(RuntimeError, match="unavailable"):
        worker.vime_dspark_check_weight_update()
    worker.model_runner.drafter.model = Draft(draft_config)
    worker.model_runner.drafter.model.fc.weight = worker.model_runner.model.weight
    with pytest.raises(RuntimeError, match="alias"):
        worker.vime_dspark_check_weight_update()


def test_active_policy_and_draft_sessions_cannot_overlap(draft_config):
    worker = Worker(Draft(draft_config))
    worker._weight_update_active = True
    with pytest.raises(RuntimeError, match="already active"):
        worker.vime_dspark_start_weight_update([{"name": "x", "shape": [1], "dtype": "float32"}], "1")


def load_engine_class(requests):
    source = ROOT / "vime/backends/vllm_utils/vllm_engine.py"
    tree = ast.parse(source.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "VLLMEngine")
    methods = {
        "start_weight_update",
        "finish_weight_update",
        "update_weights_from_tensor",
        "update_weights_from_distributed",
        "continue_generation",
    }
    cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in methods]
    cls.bases = [ast.Name(id="DSparkEngineWeightSyncMixin", ctx=ast.Load())]
    namespace = {
        "DSparkEngineWeightSyncMixin": DSparkEngineWeightSyncMixin,
        "requests": requests,
        "logger": logging.getLogger(__name__),
        "base64": base64,
        "cloudpickle": cloudpickle,
    }
    module = ast.Module(
        body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), cls],
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(module), str(source), "exec"), namespace)
    return namespace["VLLMEngine"]


class Endpoint:
    def __init__(self, worker, kind, trace, fail=None):
        self.worker, self.kind, self.trace, self.fail = worker, kind, trace, fail
        requests = SimpleNamespace(post=self.resume)
        self.actor = load_engine_class(requests)()
        self.actor.node_rank = 0
        self.actor._weight_version = "0"
        self.actor._http_base = lambda: "http://cpu-test"
        self.actor._make_request = self.request
        self.actor._post_vllm_update_weights_http = lambda info: self.request("update_weights", {"update_info": info})
        self.actor.pause_generation = self.pause
        self.actor.flush_cache = lambda: trace.append((kind, "flush"))
        self.paused = False

    def pause(self):
        self.paused = True
        self.trace.append((self.kind, "pause"))

    def resume(self, *args, **kwargs):
        assert self.paused
        assert self.actor._weight_version == self.actor._draft_weight_version
        self.paused = False
        self.trace.append((self.kind, "resume"))
        return SimpleNamespace(status_code=200, raise_for_status=lambda: None)

    def request(self, endpoint, payload):
        method = payload["method"] if endpoint == "collective_rpc" else endpoint
        self.trace.append((self.kind, method))
        if self.fail == method:
            raise RuntimeError("injected receiver failure")
        if method.startswith("vime_dspark_"):
            result = getattr(self.worker, method)(**payload.get("kwargs", {}))
            return {"results": [result]}
        if method == "start_weight_update":
            assert not self.worker._weight_update_active
            self.worker._weight_update_active = True
        elif method == "finish_weight_update":
            assert self.worker._weight_update_active
            self.worker._weight_update_active = False
        elif method in ("update_weights_chunk", "update_weights"):
            assert self.worker._weight_update_active
            with torch.no_grad():
                for name, tensor in self.worker.weight_transfer_engine.pending:
                    self.worker.model_runner.model.get_parameter(name).copy_(tensor)
        else:
            raise AssertionError(method)
        return {"ok": True}

    def __getattr__(self, name):
        return SimpleNamespace(remote=getattr(self.actor, name))

    def send(self, weights, version):
        self.worker.weight_transfer_engine.pending = weights
        info = metadata(weights)
        if self.kind == "ipc":
            self.actor.update_weights_from_tensor(
                **info, ipc_handles=[{} for _ in weights], weight_version=str(version)
            )
        else:
            self.actor.update_weights_from_distributed(
                names=info["names"],
                shapes=info["shapes"],
                dtypes=[t.dtype for _, t in weights],
                group_name="test",
                weight_version=str(version),
                packed=False,
            )


def load_sync_module(monkeypatch):
    source = ROOT / "vime/backends/megatron_utils/update_weight/dspark_sync.py"
    tree = ast.parse(source.read_text())
    tree.body = [n for n in tree.body if not isinstance(n, (ast.Import, ast.ImportFrom))]

    def gather(destination, value, group=None):
        destination[:] = [value]

    namespace = {
        "logging": logging,
        "torch": torch,
        "ray": SimpleNamespace(get=lambda refs: refs),
        "dist": SimpleNamespace(get_rank=lambda: 0, get_world_size=lambda group=None: 1, all_gather_object=gather),
        "get_gloo_group": lambda: None,
        "chunk_named_params_by_size": chunk_named_params_by_size,
        "export_dspark_model_weights": export_dspark_model_weights,
    }
    exec(compile(tree, str(source), "exec"), namespace)
    module = types.ModuleType("vime.backends.megatron_utils.update_weight.dspark_sync")
    module.__dict__.update(namespace)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return module


@pytest.mark.parametrize("snapshot", [False, True])
@pytest.mark.parametrize("kinds", [("ipc",), ("hccl",), ("ipc", "hccl")])
@pytest.mark.parametrize("fail", [None, "vime_dspark_update_weights", "vime_dspark_finish_weight_update"])
def test_policy_then_draft_transaction_routes_writes_and_commits_once(
    draft_config, monkeypatch, kinds, fail, snapshot
):
    module = load_sync_module(monkeypatch)
    trace = []
    endpoints = [
        Endpoint(Worker(Draft(draft_config)), kind, trace, fail=fail if i == len(kinds) - 1 else None)
        for i, kind in enumerate(kinds)
    ]
    policy = nn.Linear(4, 4, bias=False)
    policy.draft_model = Draft(draft_config)
    policy_weights = [("weight", torch.full_like(policy.weight, 7))]
    updater = SimpleNamespace(
        model=[policy],
        args=SimpleNamespace(dspark_pretrained_model="present", update_weight_buffer_size=128),
        weight_version=0,
        quantization_config=None,
        weights_getter=lambda: {},
        _hf_weight_iterator=SimpleNamespace(get_hf_weight_chunks=lambda weights: iter([policy_weights])),
    )

    if snapshot:
        weights = [(n, p.detach().clone()) for n, p in policy.draft_model.named_parameters()]
        updater.draft_weights_getter = lambda: weights
        # Exercise the staging branch on CPU; NPU IPC/HCCL remain runtime acceptance items.
        module.run_dspark_weight_sync.__globals__["_draft_transfer_device"] = lambda: torch.device("cpu")

    def send(chunk):
        for endpoint in endpoints:
            endpoint.send(chunk, updater.weight_version)
            assert endpoint.actor._weight_version == "0"

    if fail:
        with pytest.raises(RuntimeError, match="injected receiver failure"):
            module.run_dspark_weight_sync(updater, send, endpoints)
        assert all(endpoint.paused for endpoint in endpoints)
        assert not any(event == "resume" for _, event in trace)
        for endpoint in endpoints:
            assert endpoint.actor._weight_version == "0"
            with pytest.raises(RuntimeError, match="remain paused"):
                endpoint.actor.continue_generation()
    else:
        module.run_dspark_weight_sync(updater, send, endpoints)
        last_finish = max(i for i, (_, event) in enumerate(trace) if event == "vime_dspark_finish_weight_update")
        assert all(i > last_finish for i, (_, event) in enumerate(trace) if event == "resume")
        for endpoint in endpoints:
            assert endpoint.actor._weight_version == "1"
            assert not endpoint.paused
            torch.testing.assert_close(endpoint.worker.model_runner.model.weight, policy_weights[0][1])
            for name, parameter in policy.draft_model.named_parameters():
                torch.testing.assert_close(endpoint.worker.model_runner.drafter.model.get_parameter(name), parameter)


def test_http_200_without_worker_ack_is_not_success(draft_config):
    endpoint = Endpoint(Worker(Draft(draft_config)), "ipc", [])
    endpoint.actor._make_request = lambda *args: {"ok": True}
    with pytest.raises(RuntimeError, match="acknowledgements"):
        endpoint.actor.prepare_dspark_weight_sync("1")


def test_export_rejects_freed_storage(draft_config):
    model = nn.Module()
    model.draft_model = Draft(draft_config)
    model.draft_model.fc.weight.untyped_storage().resize_(0)
    with pytest.raises(RuntimeError, match="offloaded"):
        export_dspark_model_weights([model], use_policy_embedding=False)


def test_policy_metadata_filters_all_draft_names():
    source = ROOT / "vime/backends/megatron_utils/update_weight/hf_weight_iterator_direct.py"
    tree = ast.parse(source.read_text())
    function = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_get_megatron_local_param_infos"
    )
    names = [
        "module.module.vp_stages.0.decoder.weight",
        "module.module.vp_stages.0.draft_model.fc.weight",
        "draft_model.norm.weight",
    ]

    def gather(*, obj, object_list, group):
        object_list[:] = [obj]

    namespace = {
        "ParamInfo": lambda **kwargs: SimpleNamespace(**kwargs),
        "mpu": SimpleNamespace(
            get_pipeline_model_parallel_world_size=lambda: 1, get_expert_model_parallel_world_size=lambda: 1
        ),
        "dist": SimpleNamespace(get_rank=lambda: 0, get_world_size=lambda: 1, all_gather_object=gather),
        "get_gloo_group": lambda: None,
        "named_params_and_buffers": lambda args, model: [(n, torch.ones(2)) for n in names],
    }
    module = ast.Module(
        body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), function],
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(module), str(source), "exec"), namespace)
    assert [info.name for info in namespace[function.name](None, None)] == names[:1]


def _gloo_receiver_worker(rank, rendezvous, output_path):
    import torch.distributed as dist

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        # Validate ordinary failures reach all trainer ranks before any later phase.
        source = ROOT / "vime/backends/megatron_utils/update_weight/dspark_sync.py"
        function = next(
            n for n in ast.parse(source.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == "_phase"
        )
        namespace = {"dist": dist}
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), namespace)

        def fail_on_rank_one():
            if rank == 1:
                raise ValueError("receiver rejected chunk")

        try:
            namespace["_phase"](fail_on_rank_one, "test", None)
        except RuntimeError as exc:
            assert "rank 1" in str(exc) and "receiver rejected chunk" in str(exc)
        else:
            raise AssertionError("Failure was not propagated")
        dist.barrier()
        config = DSparkConfig(
            block_size=2,
            num_draft_layers=1,
            target_layer_ids=(0,),
            mask_token_id=6,
            num_anchors=3,
            markov_rank=2,
            hidden_size=4,
            vocab_size=8,
            org_vocab_size=8,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=2,
            intermediate_size=8,
        )
        model = Draft(config)
        weights = [(name, torch.full_like(p, i + 1)) for i, (name, p) in enumerate(model.named_parameters())]
        if rank == 0:
            for _, tensor in weights:
                dist.broadcast(tensor, src=0)
        else:
            config_module = types.ModuleType("vllm.config")
            config_module.set_current_vllm_config = lambda config: nullcontext()
            sys.modules["vllm.config"] = config_module
            worker = Worker(model)

            class GlooTransfer(Transfer):
                def receive_weights(self, info, load_weights):
                    for name, shape, dtype in zip(info["names"], info["shapes"], info["dtype_names"], strict=True):
                        tensor = torch.empty(shape, dtype=getattr(torch, dtype))
                        dist.broadcast(tensor, src=0)
                        load_weights([(name, tensor)])

            worker.weight_transfer_engine = GlooTransfer()
            before = worker.model_runner.model.weight.detach().clone()
            worker.vime_dspark_start_weight_update(manifest(weights), "7")
            worker.vime_dspark_update_weights(metadata(weights))
            worker.vime_dspark_finish_weight_update()
            for name, expected in weights:
                torch.testing.assert_close(model.get_parameter(name), expected, rtol=0, atol=0)
            torch.testing.assert_close(worker.model_runner.model.weight, before, rtol=0, atol=0)
            torch.save({"parameters": len(weights), "version": 7}, output_path)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_real_gloo_transfer_updates_draft_and_propagates_errors(tmp_path):
    result = tmp_path / "result.pt"
    torch.multiprocessing.spawn(
        _gloo_receiver_worker, args=((tmp_path / "rendezvous").as_uri(), str(result)), nprocs=2, join=True
    )
    assert torch.load(result, weights_only=True)["version"] == 7


def test_receiver_requires_loader_ack_and_version_match(draft_config):
    worker = Worker(Draft(draft_config))
    weights = [("fc.weight", torch.ones_like(worker.model_runner.drafter.model.fc.weight))]
    worker.model_runner.drafter.model.load_weights = lambda **kwargs: None
    worker.vime_dspark_start_weight_update(manifest(weights), "1")
    with pytest.raises(RuntimeError, match="actually loaded"):
        receive(worker, weights)
    endpoint = Endpoint(Worker(Draft(draft_config)), "ipc", [])
    endpoint.actor.prepare_dspark_weight_sync("2")
    endpoint.actor.start_weight_update(True)
    endpoint.actor.finish_weight_update()
    endpoint.actor._make_request = lambda *args: {
        "results": [{"dspark_protocol": 1, "ok": True, "weight_version": "1"}]
    }
    with pytest.raises(RuntimeError, match="wrong weight version"):
        endpoint.actor.start_draft_weight_update(manifest(weights))
    with pytest.raises(RuntimeError, match="remain paused"):
        endpoint.actor.continue_generation()


def test_dspark_extension_names_do_not_shadow_native_worker_methods():
    # This is vLLM's actual dir-based conflict rule, including inherited mixin methods.
    source = Path("/workspace/vllm-ascend-023/vllm_ascend/worker/worker.py")
    if not source.exists():
        pytest.skip("Local Ascend worker source unavailable")
    cls = next(n for n in ast.parse(source.read_text()).body if isinstance(n, ast.ClassDef) and n.name == "NPUWorker")
    native = {n.name for n in cls.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    extension = {name for name in dir(DSparkWeightUpdateWorkerMixin) if not name.startswith("__")}
    assert not native.intersection(extension)

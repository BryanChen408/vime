"""CPU-only regression for streamed reload validation (no NPU imports)."""
import ast
import sys
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest


def load_function(path, name, scope):
    tree = ast.parse(Path(path).read_text())
    node = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name)
    node.decorator_list = []
    exec(compile(ast.Module(body=[node], type_ignores=[]), path, "exec"), scope)
    return scope[name]


ASCEND = "/workspace/vllm-ascend/vllm_ascend/ops/fused_moe/shared_experts.py"
WORKER = str(Path(__file__).resolve().parents[1] / "vime/backends/vllm_utils/colocate_worker.py")


@pytest.mark.parametrize("loaded,active,expected", [(None, False, True), (0, False, True), (0, True, False), (9, True, False), (10, True, True)])
def test_streamed_validation_waits_for_shared_weights(loaded, active, expected):
    child = object()
    info = SimpleNamespace(can_load=lambda: active, load_numel=loaded, load_numel_total=10)
    module = ModuleType("vllm.model_executor.model_loader.reload.layerwise")
    module.LAYERWISE_INFO = {} if loaded is None else {child: info}
    shared = SimpleNamespace(layer=SimpleNamespace(modules=lambda: [child]), validate_consistency=Mock())
    ready = load_function(ASCEND, "_weights_ready_for_validation", {})
    shared._weights_ready_for_validation = lambda: ready(shared)
    original = Mock(return_value="processed")
    wrapped = load_function(ASCEND, "wrapped_process_weights", {"self": shared, "original_process_weights": original})
    with patch.dict(sys.modules, {module.__name__: module}):
        assert wrapped("layer") == "processed"
    original.assert_called_once_with("layer")
    assert shared.validate_consistency.call_count == int(expected)


@pytest.mark.parametrize("enabled,fail", [(False, False), (True, False), (True, True)])
def test_finish_checks_after_finalize_and_propagates_failure(enabled, fail):
    events = []
    def check():
        events.append("check")
        if fail:
            raise ValueError("mismatch")
    shared = SimpleNamespace(multistream_overlap=enabled, validate_consistency=check)
    model = SimpleNamespace(modules=lambda: [SimpleNamespace(ascend_shared_experts=shared)])
    worker = SimpleNamespace(_check_weight_transfer_engine=lambda: None, _weight_update_active=True,
                             _is_checkpoint_format=True, model_runner=SimpleNamespace(model=model),
                             vllm_config=None, device="cpu", model_config=None)
    config = ModuleType("vllm.config")
    config.set_current_vllm_config = lambda _: nullcontext()
    reload = ModuleType("vllm.model_executor.model_loader.reload")
    reload.finalize_layerwise_reload = lambda *_: events.append("finalize")
    finish = load_function(WORKER, "vime_finish_weight_update", {"torch": SimpleNamespace(device=lambda _: nullcontext())})
    with patch.dict(sys.modules, {config.__name__: config, reload.__name__: reload}):
        if fail:
            with pytest.raises(ValueError, match="mismatch"):
                finish(worker)
            assert worker._weight_update_active
        else:
            finish(worker)
            assert not worker._weight_update_active
    assert events == (["finalize", "check"] if enabled else ["finalize"])


def test_expert_map_patch_preserves_buffers_and_reload_exclusions():
    import torch

    class Experts(torch.nn.Module):
        @property
        def ascend_expert_map(self):
            if getattr(self, "_use_v2_model_runner", False):
                return self._expert_map
            return getattr(self, "_ascend_expert_map", None)

        @ascend_expert_map.setter
        def ascend_expert_map(self, value):
            object.__setattr__(self, "_ascend_expert_map", value)

    meta = ModuleType("vllm.model_executor.model_loader.reload.meta")
    meta.SKIP_LOAD_TENSORS = set()
    meta.SKIP_TENSORS = set()
    routed = ModuleType("vllm_ascend.ops.fused_moe.routed_experts")
    routed.AscendRoutedExperts = Experts
    install = load_function(WORKER, "_patch_ascend_expert_map_reload", {})
    original_getter = Experts.ascend_expert_map.fget
    with patch.dict(sys.modules, {meta.__name__: meta, routed.__name__: routed}):
        install()
        setter = Experts.ascend_expert_map.fset
        install()
    assert Experts.ascend_expert_map.fget is original_getter
    assert Experts.ascend_expert_map.fset is setter
    assert "_ascend_expert_map" in meta.SKIP_LOAD_TENSORS
    assert "_ascend_expert_map" in meta.SKIP_TENSORS
    layer = Experts()
    layer.ascend_expert_map = None
    for values in ([0, 1, -1], [-1, 0, 1]):
        value = torch.tensor(values)
        layer.ascend_expert_map = value
        saved = {k: v.clone() for k, v in layer.named_buffers()}
        value.zero_()
        for k, v in layer.named_buffers():
            v.copy_(saved[k])
        assert layer.ascend_expert_map.tolist() == values
        assert layer._buffers["_ascend_expert_map"] is value
        assert "_ascend_expert_map" not in layer.state_dict()
    layer._use_v2_model_runner = True
    layer._expert_map = torch.tensor([1, 0, -1])
    assert layer.ascend_expert_map is layer._expert_map

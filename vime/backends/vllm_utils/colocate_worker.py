"""Existing VIME IPC receiver, isolated from training imports for vLLM workers."""
import inspect
import logging
from typing import Any

import torch

logger = logging.getLogger(__name__)

def _device_module() -> Any:
    """Return ``torch.npu`` if NPU is available, else ``torch.cuda``.

    This avoids importing ``mindspeed.megatron_adaptor`` in the vLLM
    subprocess (it breaks ``torch.compile``'s ``aot_compile``).
    """
    try:
        import torch_npu  # noqa: F401
        return torch.npu
    except ImportError:
        return torch.cuda

def _patch_ascend_expert_map_reload() -> None:
    """Preserve the 0.28 Ascend routing map across level-2 sleep and reload."""
    from vllm.model_executor.model_loader.reload.meta import SKIP_LOAD_TENSORS, SKIP_TENSORS
    from vllm_ascend.ops.fused_moe.routed_experts import AscendRoutedExperts

    SKIP_LOAD_TENSORS.add("_ascend_expert_map")
    SKIP_TENSORS.add("_ascend_expert_map")
    if getattr(AscendRoutedExperts, "_vime_expert_map_reload_patched", False):
        return

    def set_expert_map(self, expert_map):
        self.register_buffer("_ascend_expert_map", expert_map, persistent=False)

    AscendRoutedExperts.ascend_expert_map = AscendRoutedExperts.ascend_expert_map.setter(set_expert_map)
    AscendRoutedExperts._vime_expert_map_reload_patched = True


class _VLLMHijack:
    """Monkey-patch vLLM IPC receive so CUDA IPC handles deserialize on the correct GPU."""

    @staticmethod
    def hijack() -> None:
        try:
            from vllm_ascend.worker.worker import NPUWorker
        except ImportError:
            NPUWorker = None
        if NPUWorker is not None and "is_checkpoint_format" not in inspect.signature(NPUWorker.start_weight_update).parameters:
            _patch_ascend_expert_map_reload()
            return

        from vllm.distributed.weight_transfer.ipc_engine import IPCWeightTransferEngine

        if getattr(IPCWeightTransferEngine, "_vime_receive_patched", False):
            return

        _orig = IPCWeightTransferEngine.receive_weights

        def _vime_receive_weights(self, update_info, load_weights, _orig=_orig):
            _orig(self, update_info, load_weights)

        IPCWeightTransferEngine.receive_weights = _vime_receive_weights
        IPCWeightTransferEngine._vime_receive_patched = True  # type: ignore[attr-defined]

        # vllm-ascend-023 的 NPUWorker 原生 start_weight_update 缺 weight_loader 重补丁:
        # CaMem wake_up 的 w2/w13 transpose 重接线会造出丢失 weight_loader 的裸
        # Parameter,layerwise reload 的 load_weights 会在 MoE 专家权重上炸
        # AttributeError。在引擎子进程内包一层:先 capture/restore attrs,再委托原生。
        try:
            from vllm_ascend.worker.worker import NPUWorker
        except Exception:
            NPUWorker = None
        if NPUWorker is not None and not getattr(NPUWorker, "_vime_start_patched", False):
            _orig_start = NPUWorker.start_weight_update

            def _vime_start_weight_update(self, is_checkpoint_format: bool = True, _orig=_orig_start):
                model = self.model_runner.model
                _capture_vllm_param_attrs(model)  # 首次后 no-op
                patched = _restore_vllm_param_attrs(model)
                if patched:
                    logger.debug(
                        "Re-patched weight_loader attrs on %d params: %s",
                        len(patched),
                        ", ".join(sorted(patched)[:10]),
                    )
                return _orig(self, is_checkpoint_format)

            NPUWorker.start_weight_update = _vime_start_weight_update
            NPUWorker._vime_start_patched = True  # type: ignore[attr-defined]


def _copy_vllm_param_attrs(src: torch.Tensor, dst: torch.Tensor) -> None:
    """Copy vLLM custom attrs (set via ``set_weight_attrs``) from *src* to *dst*.

    ``torch.nn.Parameter(data)`` creates a fresh tensor that drops every
    non-standard attribute, so this must be called whenever a param is
    re-created during post-weight-sync transpose (was in vllm-ascend
    worker.wake_up, now runs after :meth:`finish_weight_update`).
    """
    _SKIP = frozenset(
        {
            "data", "dtype", "device", "grad", "grad_fn", "layout",
            "name", "names", "ndim", "output_nr", "requires_grad",
            "retains_grad", "shape", "size",
        }
    )
    for key in dir(src):
        if key.startswith("_") or key in _SKIP:
            continue
        try:
            val = getattr(src, key)
        except (AttributeError, RuntimeError):
            continue
        if callable(val) and key not in ("weight_loader",):
            continue
        try:
            setattr(dst, key, val)
        except (AttributeError, TypeError, RuntimeError):
            pass


# Per-model cache of vLLM parameter attributes, keyed by ``id(model)``.
# Captured once on first start_weight_update so that weight_loader and
# friends can be re-applied after sleep level 2 (which discards param
# objects via CaMem pool reset) or after layerwise reload unfuses params.
_VLLM_PARAM_ATTRS_CACHE: dict[int, dict[str, dict[str, object]]] = {}


def _capture_vllm_param_attrs(model) -> dict[str, dict[str, object]]:
    """Iterate all named parameters of *model* and capture every non-standard
    attribute (``weight_loader``, ``weight_loader_impl``, ``output_dim``,
    ``input_dim``, etc.) into a nested dict ``{param_name: {attr: value}}``.

    The result is cached in the module-level ``_VLLM_PARAM_ATTRS_CACHE`` keyed
    by ``id(model)`` so subsequent calls are cheap.

    Returns the captured dict (same as the cached value).
    """
    model_id = id(model)
    if model_id in _VLLM_PARAM_ATTRS_CACHE:
        return _VLLM_PARAM_ATTRS_CACHE[model_id]

    _SKIP = frozenset(
        {
            "data", "dtype", "device", "grad", "grad_fn", "layout",
            "name", "names", "ndim", "output_nr", "requires_grad",
            "retains_grad", "shape", "size",
        }
    )
    captured: dict[str, dict[str, object]] = {}
    for name, param in model.named_parameters():
        attrs: dict[str, object] = {}
        for key in dir(param):
            if key.startswith("_") or key in _SKIP:
                continue
            try:
                val = getattr(param, key)
            except (AttributeError, RuntimeError):
                continue
            # Skip non-weight_loader callables — they are bound methods that
            # won't survive a param re-creation anyway.
            if callable(val) and key not in ("weight_loader", "weight_loader_impl"):
                continue
            attrs[key] = val
        if attrs:
            captured[name] = attrs

    _VLLM_PARAM_ATTRS_CACHE[model_id] = captured
    return captured


def _restore_vllm_param_attrs(model, captured: dict[str, dict[str, object]] | None = None) -> set[str]:
    """Re-apply vLLM custom attributes to model parameters.

    Uses the cached attribute map (see :func:`_capture_vllm_param_attrs`) so
    that weight syncing works after sleep level 2 (which discards param
    objects) or after layerwise reload unfuses parameters.

    Already-present attributes are NOT overwritten (idempotent), so repeated
    calls are safe.

    Returns the set of parameter names that were re-patched.
    """
    if captured is None:
        model_id = id(model)
        if model_id not in _VLLM_PARAM_ATTRS_CACHE:
            _capture_vllm_param_attrs(model)
        captured = _VLLM_PARAM_ATTRS_CACHE[model_id]

    patched: set[str] = set()
    params_dict = dict(model.named_parameters())
    for name, attrs in captured.items():
        param = params_dict.get(name)
        if param is None:
            continue
        needs_patch = False
        for key in attrs:
            if not hasattr(param, key):
                needs_patch = True
                break
        if not needs_patch:
            continue
        for key, val in attrs.items():
            if not hasattr(param, key):
                try:
                    setattr(param, key, val)
                except (AttributeError, TypeError, RuntimeError):
                    pass
        patched.add(name)
    return patched


class vLLMColocateWorkerExtension:
    """vLLM ``--worker-extension-cls`` entry for colocated IPC weight sync."""

    def __new__(cls, **kwargs):
        _VLLMHijack.hijack()
        config = kwargs.get("vllm_config")
        spec = getattr(config, "speculative_config", None)
        if spec is not None and spec.method == "dspark" and config.model_config.enable_sleep_mode:
            from vllm_ascend.worker.worker import NPUWorker
            from vime.backends.vllm_utils.dspark_sleep import install_dspark_sleep_patches
            install_dspark_sleep_patches(NPUWorker)
        return super().__new__(cls)

    # ── Three-phase weight update protocol ────────────────────────────────────
    # Mirrors SkyRL's NewInferenceWorkerWrap. Callable via /collective_rpc from
    # VLLMEngine.update_weights_chunk / update_weights_chunk on the trainer side.

    def update_weights_chunk(self, update_info: dict) -> None:
        """Receive and load a single chunk of weights via CUDA IPC.

        Accepts the ``update_info`` dict produced by
        ``VLLMEngine.update_weights`` / ``update_weights``, which
        carries ``ipc_handles_pickled`` (cloudpickle + base64 serialised CUDA
        IPC handles assembled by the trainer's
        ``IPCWeightTransferEngine.trainer_send_weights``).

        Deserialises IPC handles inline (the same pattern as SkyRL's
        NewInferenceWorkerWrap) and reconstructs each weight tensor before
        loading into the model — no dependency on
        ``weight_transfer_engine.receive_weights``.

        Args:
            update_info: Dict with keys:
                - names: list[str]
                - dtype_names: list[str]
                - shapes: list[list[int]]
                - ipc_handles_pickled: base64(cloudpickle({gpu_uuid: (func, args)}))
        """
        if not getattr(self, "_weight_update_active", False):
            raise RuntimeError("start_weight_update must be called before update_weights.")

        import base64

        import cloudpickle

        # Deserialise cloudpickle+b64 encoded IPC handles back to raw callables.
        inner = dict(update_info)
        if "ipc_handles_pickled" in inner:
            inner["ipc_handles"] = cloudpickle.loads(base64.b64decode(inner.pop("ipc_handles_pickled")))

        names: list[str] = inner["names"]
        shapes: list[list[int]] = inner["shapes"]
        ipc_handles: list[dict] = inner["ipc_handles"]

        device_index = _device_module().current_device()
        physical_gpu_id = str(_device_module().get_device_properties(device_index).uuid)

        # Reconstruct weights from per-tensor IPC handles (one handle per
        # parameter — the vLLM IPCWeightTransferEngine.trainer_send_weights
        # convention, which differs from SkyRL's single-packed-buffer approach).
        weights: list[tuple[str, torch.Tensor]] = []
        for name, _shape, ipc_handle in zip(names, shapes, ipc_handles, strict=True):
            if physical_gpu_id not in ipc_handle:
                raise ValueError(
                    f"IPC handle not found for GPU UUID {physical_gpu_id}. "
                    f"Available UUIDs: {list(ipc_handle.keys())}"
                )
            func, args = ipc_handle[physical_gpu_id]
            # Index 6 is the device_index in torch's rebuild_cuda_tensor tuple.
            # Remap to the local (receiver-side) device index.
            list_args = list(args)
            list_args[6] = device_index
            # 克隆成引擎自有 tensor:IPC 重建的是 trainer 显存的借用视图,而 layerwise
            # reload 会把未完整层的 loaded_weight 引用缓冲到后续 chunk(layerwise.py
            # loaded_weights.append(bound_args) 不拷贝);trainer 在 ray.get 返回后即
            # del + ipc_collect 并复用该显存 → 缓冲引用读到被覆写的内容(2026-08-21
            # 共享专家一致性校验炸点,仅 IPC 路径;HCCL 路径 tensor 引擎自有,无此问题)。
            # 末尾的 torch.accelerator.synchronize() 保证克隆在 RPC 返回前完成。
            weight: torch.Tensor = func(*list_args).clone()
            weights.append((name, weight))

        # Load weights into the model.
        from vllm.config import set_current_vllm_config

        model = self.model_runner.model
        with set_current_vllm_config(self.vllm_config), torch.device(self.device):
            if self._is_checkpoint_format:
                model.load_weights(weights=iter(weights))
            else:
                for name, weight in weights:
                    param = model.get_parameter(name)
                    param.copy_(weight)

        # Ensure the receiver has finished consuming the IPC tensors before
        # the sender drops its reference on the next barrier.
        torch.accelerator.synchronize()

    # ── IPC weight-update lifecycle (init / start / finish) ───────────────────
    # 当前 vllm-ascend-023 的 NPUWorker 已原生提供这三个方法(worker.py:289-375),
    # 扩展类若再定义会触发 vLLM 的"属性冲突"断言导致 WorkerProc 起不来(2026-08-21
    # 实爆)。故生命周期走原生方法;原生 start_weight_update 缺的 weight_loader
    # 重补丁由 _VLLMHijack 在引擎子进程内包装注入(见 hijack)。

    def vime_start_weight_update(self, is_checkpoint_format: bool = True) -> None:
        """0.28 RPC adapter for the existing 0.23 checkpoint/direct lifecycle."""
        self._check_weight_transfer_engine()
        if self._weight_update_active:
            raise RuntimeError("start_weight_update called while a weight update is already active.")
        self._check_nz_disabled()
        model = self.model_runner.model
        _capture_vllm_param_attrs(model)
        _restore_vllm_param_attrs(model)
        if is_checkpoint_format:
            from vllm.config import set_current_vllm_config
            from vllm.model_executor.model_loader.reload import initialize_layerwise_reload
            with set_current_vllm_config(self.vllm_config), torch.device(self.device):
                initialize_layerwise_reload(model)
        self._is_checkpoint_format = is_checkpoint_format
        self._weight_update_active = True

    def vime_finish_weight_update(self) -> None:
        """Finish the same receiver-side reload without changing trainer ordering."""
        self._check_weight_transfer_engine()
        if not self._weight_update_active:
            raise RuntimeError("start_weight_update must be called before finish_weight_update.")
        if self._is_checkpoint_format:
            from vllm.config import set_current_vllm_config
            from vllm.model_executor.model_loader.reload import finalize_layerwise_reload
            model = self.model_runner.model
            with set_current_vllm_config(self.vllm_config), torch.device(self.device):
                finalize_layerwise_reload(model, self.model_config)
            # Preserve the old optional consistency hook where the implementation provides it.
            for layer in model.modules():
                shared = getattr(layer, "ascend_shared_experts", None)
                if shared is not None and shared.multistream_overlap:
                    shared.validate_consistency()
                check = getattr(layer, "_validate_shared_expert_consistency", None)
                if getattr(layer, "multistream_overlap_shared_expert", False) and callable(check):
                    check()
        self._weight_update_active = False
        self._is_checkpoint_format = True

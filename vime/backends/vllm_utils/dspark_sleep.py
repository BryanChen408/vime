"""Frozen DSpark state in CaMem pools: CPU backup, stable VA, KV restored last."""
from contextlib import contextmanager
from functools import wraps
import logging

import torch

logger = logging.getLogger(__name__)
WEIGHTS = "vime_dspark_weights"
WORKSPACE = "vime_dspark_workspace"
DRAFT_TAGS = (WEIGHTS, WORKSPACE)


def _enabled(config):
    spec = getattr(config, "speculative_config", None)
    return (spec is not None and spec.method == "dspark"
            and config.model_config.enable_sleep_mode)


@contextmanager
def _pool(allocator, tag):
    old = allocator.current_tag
    if old == tag:
        yield
        return
    try:
        if tag in allocator.allocator_and_pools:
            # Reuse the pool: replacing it every decoding step loses allocator ownership.
            allocator.current_tag = tag
            pool, _ = allocator.allocator_and_pools[tag]
            with torch.npu.memory.use_mem_pool(pool):
                yield
        else:
            with allocator.use_memory_pool(tag=tag):
                yield
    finally:
        allocator.current_tag = old


def _check_draft_tensors(drafter, target, allocator):
    def storage(tensor):
        return tensor.untyped_storage().data_ptr()
    target_storages = {storage(t) for t in list(target.parameters()) + list(target.buffers())
                       if t.numel() and t.device.type not in ("cpu", "meta")}
    pools = [(ptr, ptr + data.handle[1], data.tag)
             for ptr, data in allocator.pointer_to_data.items()]
    for name, tensor in list(drafter.model.named_parameters()) + list(drafter.model.named_buffers()):
        if not tensor.numel() or tensor.device.type == "cpu":
            continue
        if tensor.device.type == "meta":
            raise RuntimeError(f"DSpark tensor is not materialized: {name}")
        ptr = storage(tensor)
        if ptr in target_storages:
            continue  # Shared target tensors must never be restored from a draft backup.
        if not any(lo <= ptr < hi and tag in DRAFT_TAGS for lo, hi, tag in pools):
            raise RuntimeError(f"DSpark tensor outside CPU-offloaded pools: {name}")


def install_dspark_sleep_patches(worker_cls):
    from vllm_ascend.device_allocator.camem import CaMemAllocator
    from vllm_ascend.spec_decode.dspark_proposer import AscendDSparkProposer

    if getattr(worker_cls, "_vime_dspark_sleep_patched", False):
        return

    original_init = AscendDSparkProposer.__init__
    @wraps(original_init)
    def init(self, vllm_config, *args, **kwargs):
        if not _enabled(vllm_config):
            return original_init(self, vllm_config, *args, **kwargs)
        with _pool(CaMemAllocator.get_instance(), WORKSPACE):
            return original_init(self, vllm_config, *args, **kwargs)
    AscendDSparkProposer.__init__ = init

    def wrap_method(name, tag):
        original = getattr(AscendDSparkProposer, name)
        @wraps(original)
        def wrapped(self, *args, **kwargs):
            if not _enabled(self.vllm_config):
                return original(self, *args, **kwargs)
            with _pool(CaMemAllocator.get_instance(), tag):
                return original(self, *args, **kwargs)
        setattr(AscendDSparkProposer, name, wrapped)

    wrap_method("load_model", WEIGHTS)
    for name in ("propose", "dummy_run", "initialize_attn_backend",
                 "set_inputs_first_pass", "set_per_group_attn_metadata"):
        wrap_method(name, WORKSPACE)

    original_sleep = CaMemAllocator.sleep
    @wraps(original_sleep)
    def sleep(self, offload_tags=None):
        if not any(data.tag in DRAFT_TAGS for data in self.pointer_to_data.values()):
            return original_sleep(self, offload_tags=offload_tags)
        tags = ((self.default_tag,) if offload_tags is None else
                (offload_tags,) if isinstance(offload_tags, str) else tuple(offload_tags))
        size = sum(data.handle[1] for data in self.pointer_to_data.values() if data.tag in DRAFT_TAGS)
        result = original_sleep(self, offload_tags=tuple(dict.fromkeys((*tags, *DRAFT_TAGS))))
        self._vime_dspark_sleeping = True
        logger.info("DSpark sleep: backed up %d bytes to CPU; device pools unmapped", size)
        return result
    CaMemAllocator.sleep = sleep

    original_wake = CaMemAllocator.wake_up
    @wraps(original_wake)
    def wake(self, tags=None):
        if not any(data.tag in DRAFT_TAGS for data in self.pointer_to_data.values()):
            return original_wake(self, tags=tags)
        if tags is None or ("weights" in tags and "kv_cache" in tags):
            raise RuntimeError("DSpark requires separate weights then kv_cache wake-up")
        if "kv_cache" in tags and getattr(self, "_vime_dspark_sleeping", False):
            raise RuntimeError("Restore DSpark weights before waking KV cache")
        expanded = list(dict.fromkeys([*tags, *DRAFT_TAGS])) if "weights" in tags else tags
        result = original_wake(self, tags=expanded)
        if "weights" in tags:
            self._vime_dspark_sleeping = False
            logger.info("DSpark wake: CPU backups restored before KV cache")
        return result
    CaMemAllocator.wake_up = wake

    original_worker_sleep = worker_cls.sleep
    @wraps(original_worker_sleep)
    def worker_sleep(self, level=1):
        if _enabled(self.vllm_config):
            allocator = CaMemAllocator.get_instance()
            if getattr(allocator, "_vime_dspark_sleeping", False):
                return  # Do not read target buffers from already-unmapped storage.
            drafter = self.model_runner.drafter
            if not isinstance(drafter, AscendDSparkProposer):
                raise RuntimeError("Frozen DSpark sleep supports AscendDSparkProposer only")
            _check_draft_tensors(drafter, self.model_runner.model, allocator)
            from vllm_ascend.ascend_config import get_ascend_config
            config = get_ascend_config().rl_config
            native_cleanup = config.enabled and config.sleep_mode_extra_cleanup
            self._vime_dspark_recapture = self.model_runner.use_aclgraph and not native_cleanup
            if self._vime_dspark_recapture:
                # Reuse Ascend's graph cleanup so speculative graph outputs do not
                # remain device-resident through training. HCCL policy is unchanged.
                self.sleep_wakeup_manager.acl_graph.sleep()
        return original_worker_sleep(self, level=level)
    worker_cls.sleep = worker_sleep

    original_worker_wake = worker_cls.wake_up
    @wraps(original_worker_wake)
    def worker_wake(self, tags=None):
        if _enabled(self.vllm_config) and tags and "kv_cache" in tags:
            if getattr(self, "_weight_update_active", False):
                raise RuntimeError("Finish target weight update before restoring DSpark KV/graphs")
        result = original_worker_wake(self, tags=tags)
        if tags and "kv_cache" in tags and getattr(self, "_vime_dspark_recapture", False):
            self.sleep_wakeup_manager.acl_graph.wakeup(tags)
            self._vime_dspark_recapture = False
        return result
    worker_cls.wake_up = worker_wake
    worker_cls._vime_dspark_sleep_patched = True

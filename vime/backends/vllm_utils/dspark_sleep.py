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
    # CaMem C callbacks are borrowed references; reused pools must keep them alive.
    for name in ("python_malloc_callback", "python_free_callback"):
        if name not in allocator.__dict__:
            setattr(allocator, name, getattr(allocator, name))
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


def _check_draft_tensors(drafter, target, allocator, claim_shared_blocks=False):
    def storage(tensor):
        return tensor.untyped_storage().data_ptr()
    target_storages = {storage(t) for t in list(target.parameters()) + list(target.buffers())
                       if t.numel() and t.device.type not in ("cpu", "meta")}
    claimed_bytes = 0
    pools = [(ptr, ptr + data.handle[1], data)
             for ptr, data in allocator.pointer_to_data.items()]
    for name, tensor in list(drafter.model.named_parameters()) + list(drafter.model.named_buffers()):
        if not tensor.numel() or tensor.device.type == "cpu":
            continue
        if tensor.device.type == "meta":
            raise RuntimeError(f"DSpark tensor is not materialized: {name}")
        ptr = storage(tensor)
        if ptr in target_storages:
            continue  # Shared target tensors must never be restored from a draft backup.
        data = next((data for lo, hi, data in pools if lo <= ptr < hi), None)
        if data is not None and data.tag == "weights" and claim_shared_blocks:
            # NPU small allocations can share a main-weight block across nested pools.
            # Restore the whole block before the normal main-model weight update.
            data.tag = WEIGHTS
            claimed_bytes += data.handle[1]
        if data is None or data.tag not in DRAFT_TAGS:
            raise RuntimeError(f"DSpark tensor outside CPU-offloaded pools: {name}")
    return claimed_bytes



def _clear_draft_graphs(worker):
    from vllm_ascend.compilation import acl_graph
    from vllm_ascend.device_allocator.sleep_mem_optimized import AclGraphSleepWakeupManager

    runner = worker.model_runner
    drafter = runner.drafter
    if not getattr(drafter, "use_cuda_graph", False):
        return []
    wrapper = drafter._runnable
    if not isinstance(wrapper, acl_graph.ACLGraphWrapper):
        raise RuntimeError("DSpark graph wrapper is missing")
    captured = set(wrapper.concrete_aclgraph_entries)
    descriptors = []
    mapped_keys = set()
    for mode, targets in runner.cudagraph_dispatcher.get_capture_descs():
        for target in targets:
            _, mapped = drafter.build_draft_graph_descriptor(mode, target)
            if mapped in captured:
                descriptors.append((mode, target))
                mapped_keys.add(mapped)
    if captured != mapped_keys:
        raise RuntimeError("Cannot reconstruct DSpark graph descriptors without touching target graphs")
    for params in (acl_graph._draft_graph_params, acl_graph._draft_graph_prefill_params):
        AclGraphSleepWakeupManager.clear_attention_workspaces(params)
        AclGraphSleepWakeupManager.reset_graph_params(params)
    wrapper.concrete_aclgraph_entries.clear()
    wrapper.first_run_finished = False
    return descriptors


def _restore_draft_graphs(worker, descriptors):
    if not descriptors:
        return
    from vllm.compilation import monitor
    from vllm.config import set_current_vllm_config
    from vllm_ascend.worker.model_runner_v1 import _torch_cuda_wrapper, graph_capture

    was_enabled = monitor.cudagraph_capturing_enabled
    monitor.set_cudagraph_capturing_enabled(True)
    try:
        with set_current_vllm_config(worker.vllm_config), _torch_cuda_wrapper(), graph_capture(device=worker.device):
            torch.npu.synchronize()
            for mode, desc in descriptors:
                worker.model_runner.drafter.dummy_run(
                    num_tokens=desc.num_tokens,
                    num_reqs=desc.num_reqs,
                    aclgraph_runtime_mode=mode,
                    batch_descriptor=desc,
                )
                torch.npu.synchronize()
    finally:
        monitor.set_cudagraph_capturing_enabled(was_enabled)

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
            # NPU graph capture clears the cache and cannot run inside use_mem_pool.
            # Persistent inputs are pooled separately; graph outputs are freed on sleep.
            if name in ("propose", "dummy_run") and getattr(self, "use_cuda_graph", False):
                return original(self, *args, **kwargs)
            allocator = CaMemAllocator.get_instance()
            with _pool(allocator, tag):
                result = original(self, *args, **kwargs)
                if name == "load_model":
                    target = args[0] if args else kwargs["model"]
                    claimed = _check_draft_tensors(self, target, allocator, claim_shared_blocks=True)
                    logger.info("DSpark shared allocation blocks: backing up %d additional bytes", claimed)
                return result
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
            self.prepare_kv_cache_for_sleep()
            drafter = self.model_runner.drafter
            if not isinstance(drafter, AscendDSparkProposer):
                raise RuntimeError("Frozen DSpark sleep supports AscendDSparkProposer only")
            _check_draft_tensors(drafter, self.model_runner.model, allocator)
            from vllm_ascend.ascend_config import get_ascend_config
            config = get_ascend_config().rl_config
            native_cleanup = config.enabled and config.sleep_mode_extra_cleanup
            self._vime_dspark_capture_descs = (
                _clear_draft_graphs(self) if not native_cleanup else []
            )
        return original_worker_sleep(self, level=level)
    worker_cls.sleep = worker_sleep

    original_worker_wake = worker_cls.wake_up
    @wraps(original_worker_wake)
    def worker_wake(self, tags=None):
        if _enabled(self.vllm_config) and tags and "kv_cache" in tags:
            if getattr(self, "_weight_update_active", False):
                raise RuntimeError("Finish target weight update before restoring DSpark KV/graphs")
        result = original_worker_wake(self, tags=tags)
        if tags and "kv_cache" in tags:
            descriptors = getattr(self, "_vime_dspark_capture_descs", [])
            _restore_draft_graphs(self, descriptors)
            self._vime_dspark_capture_descs = []
        return result
    worker_cls.wake_up = worker_wake
    worker_cls._vime_dspark_sleep_patched = True

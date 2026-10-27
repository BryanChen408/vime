"""One paused policy + draft transaction for IPC, HCCL and hybrid layouts."""

import logging

import ray
import torch
import torch.distributed as dist

from vime.utils.common import is_npu
from vime.utils.distributed_utils import get_gloo_group
from vime.utils.misc import chunk_named_params_by_size

from ..dspark.export import export_dspark_model_weights

logger = logging.getLogger(__name__)


def _phase(action, label, group):
    """Propagate ordinary RPC/validation failures to every trainer rank."""
    result = None
    error = None
    try:
        result = action()
    except Exception as exc:
        error = f"rank {dist.get_rank()}: {type(exc).__name__}: {exc}"
    errors = [None] * dist.get_world_size(group)
    dist.all_gather_object(errors, error, group=group)
    if any(errors):
        raise RuntimeError(f"DSpark sync failed during {label}: " + "; ".join(e for e in errors if e))
    return result


def _send_chunks(chunks, send_chunk, group, label):
    iterator = iter(chunks)
    count = 0
    while True:
        chunk = _phase(lambda: next(iterator, None), f"{label} export", group)
        done = [None] * dist.get_world_size(group)
        dist.all_gather_object(done, chunk is None, group=group)
        if any(done):
            if not all(done):
                raise RuntimeError(f"DSpark {label} bucket counts differ across trainer ranks")
            break
        _phase(lambda chunk=chunk: send_chunk(chunk), f"{label} transfer", group)
        count += 1
    if not count:
        raise RuntimeError(f"DSpark {label} source is empty")


def run_dspark_weight_sync(updater, send_chunk, engines):
    """Reuse sender-specific transport; all ranks participate in both phases.

    On failure no resume is issued. Abort releases only the draft session;
    a failed native policy reload or a broken collective may require worker
    restart. We cannot roll back tensors already copied to an inference model.
    """
    group = get_gloo_group()
    rank = dist.get_rank()
    updater.weight_version += 1

    def call_all(method, **kwargs):
        if rank == 0:
            return ray.get([getattr(engine, method).remote(**kwargs) for engine in engines])

    try:

        def validate_layout():
            if not engines:
                raise ValueError("DSpark synchronization requires at least one rollout engine")
            if updater.quantization_config:
                raise ValueError("DSpark synchronization currently requires unquantized policy/draft weights")

        _phase(validate_layout, "configuration", group)
        weights = _phase(
            lambda: (
                updater.draft_weights_getter()
                if hasattr(updater, "draft_weights_getter")
                else export_dspark_model_weights(
                    updater.model, use_policy_embedding=not updater.args.dspark_pretrained_model
                )
            ),
            "draft source validation",
            group,
        )
        manifest = [
            {"name": name, "shape": list(tensor.shape), "dtype": str(tensor.dtype).removeprefix("torch.")}
            for name, tensor in weights
        ]
        manifests = [None] * dist.get_world_size(group)
        dist.all_gather_object(manifests, manifest, group=group)
        if any(other != manifest for other in manifests):
            raise RuntimeError("DSpark parameter manifests differ across trainer ranks")
        _phase(
            lambda: call_all("prepare_dspark_weight_sync", weight_version=str(updater.weight_version)),
            "receiver preflight",
            group,
        )
        _phase(lambda: call_all("pause_generation"), "pause", group)
        _phase(lambda: call_all("flush_cache"), "cache flush", group)
        _phase(lambda: call_all("start_weight_update", is_checkpoint_format=True), "policy start", group)
        local_weights = _phase(updater.weights_getter, "policy source", group)
        _send_chunks(updater._hf_weight_iterator.get_hf_weight_chunks(local_weights), send_chunk, group, "policy")
        _phase(lambda: call_all("finish_weight_update"), "policy finish", group)
        _phase(lambda: call_all("start_draft_weight_update", manifest=manifest), "draft start", group)
        # Stage one bucket at a time, without restoring or rebinding model parameters.
        if hasattr(updater, "draft_weights_getter"):
            device = _phase(_draft_transfer_device, "draft transfer device", group)
            draft_chunks = (
                [(name, tensor.to(device=device).contiguous()) for name, tensor in chunk]
                for chunk in chunk_named_params_by_size(weights, chunk_size=updater.args.update_weight_buffer_size)
            )
        else:
            draft_chunks = chunk_named_params_by_size(weights, chunk_size=updater.args.update_weight_buffer_size)
        _send_chunks(
            draft_chunks,
            send_chunk,
            group,
            "draft",
        )
        _phase(lambda: call_all("finish_weight_update"), "draft finish", group)
        _phase(lambda: call_all("validate_dspark_weight_sync"), "validate complete update", group)
        _phase(lambda: call_all("commit_dspark_weight_sync"), "version commit", group)
        if rank == 0:
            # Preserve the non-colocate gateway version handoff before resume.
            try:
                from vime_bridge.version_span import push_policy_version_to_gateway

                push_policy_version_to_gateway(updater.args, updater.weight_version)
            except Exception as exc:
                logger.warning("DSpark gateway version notification failed: %s", exc)
        _phase(lambda: call_all("continue_generation"), "resume", group)
    except Exception:
        if rank == 0:
            # If resume partially succeeded, stop every endpoint again.
            for engine in engines:
                try:
                    ray.get(engine.pause_generation.remote())
                except Exception:
                    logger.exception("Could not keep DSpark engine paused after failed sync")
                try:
                    ray.get(engine.abort_dspark_weight_sync.remote())
                except Exception:
                    logger.exception("Could not abort DSpark session; engine restart is required")
        raise


def _draft_transfer_device():
    if is_npu():
        return torch.device("npu", torch.npu.current_device())
    return torch.device("cuda", torch.cuda.current_device())

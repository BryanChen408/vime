"""CPU integration contracts for model-provider and train_one_step DSpark wiring.

Execute production entry functions with a small policy and a CPU scheduler /
optimizer adapter. This does not stand up Megatron DDP, NPU or a vLLM engine.
"""

import argparse
import ast
import copy
import inspect
import math
import os
import re
import sys
import types
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from vime.backends.megatron_utils.dspark.hidden_capture import forward_with_dspark
from vime.backends.megatron_utils.dspark.loss import build_combined_loss_fn, compute_dspark_loss
from vime.backends.megatron_utils.dspark.training import make_dspark_batch
from vime.utils.dspark import add_dspark_arguments, validate_dspark_args

NUM_GPUS = 0
pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[1]


def load_functions(relative_path, names, namespace):
    """Execute unchanged production function bodies without accelerator-only imports."""
    source = ROOT / relative_path
    tree = ast.parse(source.read_text())
    body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert len(body) == len(names)
    module = ast.Module(
        body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *body],
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(module), str(source), "exec"), namespace)
    return namespace


class TinyDecoder(nn.Module):
    def __init__(self, recompute):
        super().__init__()
        self.layers = nn.ModuleList([nn.Sequential(nn.Linear(8, 8), nn.Tanh()) for _ in range(3)])
        for i, layer in enumerate(self.layers):
            layer.layer_number = i + 1
        self.final_layernorm = nn.RMSNorm(8)
        self.recompute = recompute
        self.last_normalized = None

    def forward(self, hidden):
        for layer in self.layers:
            hidden = (
                checkpoint(layer, hidden, use_reentrant=True)
                if self.recompute and hidden.requires_grad
                else layer(hidden)
            )
        hidden = self.final_layernorm(hidden)
        self.last_normalized = hidden.detach()
        return hidden


class TinyPolicy(nn.Module):
    def __init__(self, *, chunked=False, tied=False, recompute=False):
        super().__init__()
        self.embedding = nn.Embedding(12, 8)
        self.decoder = TinyDecoder(recompute)
        self.output_layer = nn.Linear(8, 12, bias=False)
        self.config = SimpleNamespace(
            hidden_size=8, num_attention_heads=2, num_query_groups=1, kv_channels=4, sequence_parallel=False
        )
        self.share_embeddings_and_output_weights = tied
        self.chunked = chunked
        self.forward_stages = []
        self.forward_kwargs_seen = []

    def shared_embedding_or_output_weight(self):
        return self.embedding.weight

    def forward(self, input_ids, **kwargs):
        self.forward_kwargs_seen.append(kwargs)
        self.forward_stages.append(os.environ.get("ROUTING_REPLAY_STAGE"))
        hidden = self.decoder(self.embedding(input_ids).transpose(0, 1)).transpose(0, 1).contiguous()
        weight = self.embedding.weight if self.share_embeddings_and_output_weights else self.output_layer.weight
        if self.chunked:
            hidden._lm_head_weight = weight
            return hidden
        return F.linear(hidden, weight)

    def zero_grad_buffer(self):
        pass


@pytest.fixture(autouse=True)
def megatron_unwrap(monkeypatch):
    utils = types.ModuleType("megatron.core.utils")
    utils.unwrap_model = lambda model: model
    monkeypatch.setitem(sys.modules, "megatron.core.utils", utils)


def args_for_training(freeze=False, enabled=True):
    args = add_dspark_arguments(argparse.ArgumentParser()).parse_args(
        [
            "--dspark-block-size",
            "2",
            "--dspark-num-draft-layers",
            "1",
            "--dspark-target-layer-ids",
            "0",
            "2",
            "--dspark-mask-token-id",
            "10",
            "--dspark-num-anchors",
            "8",
            "--dspark-markov-rank",
            "3",
            "--dspark-intermediate-size",
            "16",
        ]
    )
    vars(args).update(
        dspark_freeze_policy=freeze,
        train_backend="megatron",
        vllm_speculative_config={"method": "dspark"} if enabled else None,
        num_layers=3,
        hidden_size=8,
        vocab_size=11,
        padded_vocab_size=12,
        only_train_params_name_list=None,
        freeze_params_name_list=None,
        calculate_per_token_loss=False,
        loss_type="sft_loss",
        custom_megatron_before_train_step_hook_path=None,
        data_pad_size_multiplier=1,
        qkv_format="thd",
        allgather_cp=False,
        enable_mtp_training=False,
        seq_length=12,
        micro_batch_size=2,
        decoder_seq_length=None,
        check_for_nan_in_loss_and_grad=True,
        ci_test=False,
    )
    validate_dspark_args(args)
    return args


def provide(args, *, role="actor", **policy_options):
    # The actual wrapper is shared by raw, bridge and custom construction paths.
    policy = TinyPolicy(**policy_options)
    namespace = load_functions(
        "vime/backends/megatron_utils/model_provider.py",
        {"wrap_model_provider_with_freeze", "get_model_provider_func", "freeze_model_params"},
        {
            "inspect": inspect,
            "re": re,
            "_get_model_provider_func": lambda args, role: lambda pre_process=True, post_process=True: policy,
        },
    )
    result = namespace["get_model_provider_func"](args, role)()
    assert result is policy
    return result


def make_batch(layout="thd", second_tokens=None):
    rows = [torch.tensor([1, 2, 3, 4, 5]), torch.tensor([5, 6, 7, 8]) if second_tokens is None else second_tokens]
    if layout == "thd":
        tokens = torch.cat([*rows, torch.tensor([0, 0, 0])]).unsqueeze(0)
        packed = SimpleNamespace(cu_seqlens_q=torch.tensor([0, 5, 9, 12]))
    else:
        tokens = torch.stack([F.pad(row, (0, 6 - len(row))) for row in rows])
        packed = None
    return {
        "tokens": tokens,
        "packed_seq_params": packed,
        "total_lengths": [5, 4],
        "response_lengths": [3, 3],
        "loss_masks": [torch.ones(3), torch.tensor([1.0, 0.0, 1.0])],
        "multimodal_train_inputs": None,
        "full_loss_masks": torch.zeros_like(tokens, dtype=torch.float32),
    }


def forward(policy, args, batch):
    return forward_with_dspark(
        policy,
        {"input_ids": batch["tokens"], "packed_seq_params": batch["packed_seq_params"]},
        batch,
        args.dspark_target_layer_ids,
        freeze_policy=args.dspark_freeze_policy,
    )


@pytest.mark.parametrize("layout", ["thd", "bshd"])
def test_unpack_uses_label_mask_and_drops_padding(layout):
    batch = make_batch(layout)
    hidden = torch.randn(*batch["tokens"].T.shape, 16)
    normalized = torch.randn(*batch["tokens"].T.shape, 8)
    unpacked = make_dspark_batch(batch, hidden, normalized)
    assert unpacked["input_ids"].tolist() == [[1, 2, 3, 4, 5], [5, 6, 7, 8, 0]]
    assert unpacked["loss_mask"].tolist() == [[0, 0, 1, 1, 1], [0, 1, 0, 1, 0]]
    assert unpacked["target_hidden_states"].shape == (2, 5, 16)
    assert torch.count_nonzero(unpacked["target_hidden_states"][1, 4:]) == 0


@pytest.mark.parametrize("chunked", [False, True])
@pytest.mark.parametrize("tied", [False, True])
def test_teacher_uses_normalized_policy_head_and_crops_padding(chunked, tied):
    torch.manual_seed(10)
    args = args_for_training()
    policy = provide(args, chunked=chunked, tied=tied)
    with torch.no_grad():
        # Deliberately make pretrained draft head different from current policy.
        policy.draft_model.lm_head.weight.fill_(42)
    batch = make_batch()
    _, outputs, _ = forward(policy, args, batch)
    weight = policy.embedding.weight if tied else policy.output_layer.weight
    expected = F.linear(policy.decoder.last_normalized[:, 0], weight)[:, :11]
    assert outputs.draft_logits.shape[-1] == 11
    # First sequence anchors are 2,3; predict labels at 3,4 and 4 respectively.
    torch.testing.assert_close(outputs.aligned_target_logits[0, 0, 0], expected[2])
    torch.testing.assert_close(outputs.aligned_target_logits[0, 0, 1], expected[3])
    torch.testing.assert_close(outputs.aligned_target_logits[0, 1, 0], expected[3])
    assert not outputs.aligned_target_logits.requires_grad
    draft_loss, _ = compute_dspark_loss(outputs=outputs, config=policy.draft_model.config)
    draft_loss.backward()
    assert all(p.grad is None for name, p in policy.named_parameters() if not name.startswith("draft_model."))
    assert policy.draft_model.fc.weight.grad.abs().sum() > 0


def test_packed_samples_cannot_leak_into_other_draft_rows():
    torch.manual_seed(11)
    args = args_for_training()
    policy = provide(args)
    _, baseline, _ = forward(policy, args, make_batch())
    _, changed, _ = forward(policy, args, make_batch(second_tokens=torch.tensor([9, 9, 9, 9])))
    torch.testing.assert_close(baseline.draft_logits[0], changed.draft_logits[0], rtol=0, atol=0)
    assert baseline.eval_mask[0].sum() == 3
    # Discontinuous response mask has no two consecutive supervised tokens.
    assert not baseline.eval_mask[1].any()


def test_actor_only_attachment_and_optimizer_visibility():
    args = args_for_training(freeze=True)
    policy = provide(args)
    trainable = {name for name, p in policy.named_parameters() if p.requires_grad}
    assert trainable and all(name.startswith("draft_model.") for name in trainable)
    assert "draft_model.fc.weight" in trainable
    assert "draft_model.embed_tokens.weight" not in trainable
    optimizer = torch.optim.SGD([p for p in policy.parameters() if p.requires_grad], lr=0.1)
    assert any(p is policy.draft_model.fc.weight for group in optimizer.param_groups for p in group["params"])
    assert not hasattr(provide(args, role="critic"), "draft_model")
    assert not hasattr(provide(args_for_training(enabled=False)), "draft_model")


class CPUOptimizer:
    def __init__(self, policy):
        self.policy = policy
        self.inner = torch.optim.SGD([p for p in policy.parameters() if p.requires_grad], lr=0.03)
        self.grads = {}

    def zero_grad(self):
        self.inner.zero_grad(set_to_none=True)

    def step(self):
        self.grads = {
            name: p.grad.detach().clone() for name, p in self.policy.named_parameters() if p.grad is not None
        }
        norm = sum(g.float().square().sum() for g in self.grads.values()).sqrt().item()
        self.inner.step()
        return True, norm, 0


def run_train_step(args, policy, batches, monkeypatch):
    optimizer = CPUOptimizer(policy)
    scheduler = SimpleNamespace(increments=[])
    scheduler.step = lambda increment: scheduler.increments.append(increment)
    calls = {"policy_loss": 0}

    def policy_loss_fn(args, batch, num_microbatches, global_batch_size, logits):
        calls["policy_loss"] += 1
        if hasattr(logits, "_lm_head_weight"):
            logits = F.linear(logits, logits._lm_head_weight)
        loss = logits.square().mean()
        return (
            loss,
            torch.tensor(1),
            {
                "keys": ["policy_loss"],
                "values": torch.tensor([0.0, loss.item() * global_batch_size / num_microbatches]),
            },
        )

    def schedule(**kwargs):
        metrics = []
        for _ in range(kwargs["num_microbatches"]):
            output, loss_fn = kwargs["forward_step_func"](kwargs["data_iterator"][0], kwargs["model"][0])
            loss, denominator, log = loss_fn(output)
            (loss / denominator.clamp(min=1) / kwargs["num_microbatches"]).backward()
            metrics.append(log)
        return metrics

    mpu = SimpleNamespace(
        is_pipeline_last_stage=lambda **kwargs: True,
        get_context_parallel_world_size=lambda: 1,
        get_data_parallel_group=lambda **kwargs: None,
    )
    metrics_namespace = load_functions(
        "vime/backends/megatron_utils/cp_utils.py",
        {"reduce_train_step_metrics"},
        {"dist": SimpleNamespace(all_reduce=lambda *args, **kwargs: None)},
    )
    namespace = load_functions(
        "vime/backends/megatron_utils/model.py",
        {"train_one_step"},
        {
            "get_args": lambda: args,
            "get_batch": lambda iterator, *a: next(iterator),
            "os": os,
            "math": math,
            "torch": torch,
            "partial": partial,
            "mpu": mpu,
            "loss_function": policy_loss_fn,
            "get_forward_backward_func": lambda: schedule,
            "_log_npu_mem": lambda *a: None,
            "_wrap_forward_step_with_microbatch_pbar": lambda f, pbar: f,
            "reduce_train_step_metrics": metrics_namespace["reduce_train_step_metrics"],
        },
    )
    monkeypatch.setenv("ENABLE_ROUTING_REPLAY", "1")
    monkeypatch.setenv("ROUTING_REPLAY_STAGE", "replay_backward")
    monkeypatch.delenv("VIME_EMPTY_CACHE_PER_STEP", raising=False)
    metrics, norm = namespace["train_one_step"](
        args, 0, 0, [iter(batches)], [policy], optimizer, scheduler, len(batches), 4
    )
    assert scheduler.increments == [4]
    assert os.environ["ROUTING_REPLAY_STAGE"] == "replay_backward"
    assert all(stage == "replay_forward" for stage in policy.forward_stages)
    assert math.isfinite(norm) and norm > 0
    return optimizer, metrics, calls


@pytest.mark.parametrize("freeze", [False, True])
@pytest.mark.parametrize("layout", ["thd", "bshd"])
@pytest.mark.parametrize("chunked,recompute", [(False, False), (True, True)])
def test_train_one_step_updates_expected_parameters(freeze, layout, chunked, recompute, monkeypatch):
    torch.manual_seed(12)
    args = args_for_training(freeze=freeze)
    args.qkv_format = layout
    policy = provide(args, chunked=chunked, recompute=recompute)
    before = {name: p.detach().clone() for name, p in policy.named_parameters()}
    optimizer, metrics, calls = run_train_step(args, policy, [make_batch(layout), make_batch(layout)], monkeypatch)
    assert metrics["dspark/total_loss"] > 0
    assert calls["policy_loss"] == (0 if freeze else 2)
    assert not torch.equal(before["draft_model.fc.weight"], policy.draft_model.fc.weight)
    assert any(name.startswith("draft_model.") for name in optimizer.grads)
    for name, p in policy.named_parameters():
        if name in ("draft_model.embed_tokens.weight", "draft_model.lm_head.weight") or (
            freeze and not name.startswith("draft_model.")
        ):
            torch.testing.assert_close(p, before[name], rtol=0, atol=0)
            assert name not in optimizer.grads
    if not freeze:
        assert not torch.equal(before["embedding.weight"], policy.embedding.weight)
    assert all(not module._forward_hooks for module in policy.modules())


def test_disabled_training_keeps_original_loss_path(monkeypatch):
    args = args_for_training(enabled=False)
    policy = provide(args)
    optimizer, metrics, calls = run_train_step(args, policy, [make_batch()], monkeypatch)
    assert calls["policy_loss"] == 1
    assert list(metrics) == ["policy_loss"]
    assert not any(name.startswith("draft_model.") for name in optimizer.grads)


def test_microbatch_scaling_and_report_are_consistent(monkeypatch):
    torch.manual_seed(13)
    args = args_for_training(freeze=True)
    once = provide(args)
    twice = copy.deepcopy(once)
    optimizer1, metrics1, _ = run_train_step(args, once, [make_batch()], monkeypatch)
    optimizer2, metrics2, _ = run_train_step(args, twice, [make_batch(), make_batch()], monkeypatch)
    for name in optimizer1.grads:
        torch.testing.assert_close(optimizer1.grads[name], optimizer2.grads[name], rtol=1e-5, atol=1e-7)
    assert metrics1 == pytest.approx(metrics2)


@pytest.mark.parametrize(
    "field,value",
    [
        ("calculate_per_token_loss", True),
        ("mtp_num_layers", 1),
        ("only_train_params_name_list", [".*"]),
        ("freeze_params_name_list", [".*"]),
        ("fp8", "hybrid"),
    ],
)
def test_unsupported_training_combinations_fail_early(field, value):
    args = args_for_training()
    setattr(args, field, value)
    with pytest.raises(ValueError):
        validate_dspark_args(args)


def test_disabled_dspark_preserves_mtp_forward_kwargs(monkeypatch):
    args = args_for_training(enabled=False)
    args.enable_mtp_training = True
    policy = provide(args)
    batch = make_batch()
    run_train_step(args, policy, [batch], monkeypatch)
    assert policy.forward_kwargs_seen[0]["mtp_kwargs"]["mtp_labels"] is batch["tokens"]


def _distributed_loss_worker(rank, rendezvous, result_path):
    import torch.distributed as dist
    from vime.backends.megatron_utils.dspark.common import DSparkConfig, DSparkForwardOutput

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    # This test creates a Gloo DP group, not Megatron model-parallel groups.
    # Select it explicitly even when a real Megatron checkout is importable.
    dp_adapter = patch(
        "vime.backends.megatron_utils.dspark.loss._data_parallel_group_and_size",
        return_value=(dist.group.WORLD, dist.get_world_size()),
    )
    dp_adapter.start()
    try:
        parameter = torch.tensor([0.3, -0.7, 0.1, 0.9, -0.2], requires_grad=True)
        config = DSparkConfig(block_size=2, confidence_head_alpha=0)
        args = SimpleNamespace(dspark_freeze_policy=True, calculate_per_token_loss=False)
        logs = []
        for microbatch in range(2):
            mask = torch.tensor([[[1, 1]]] if rank == 0 else [[[1, 0]]], dtype=torch.bool)
            if microbatch == 1:
                mask = torch.tensor([[[1, 0]]] if rank == 0 else [[[0, 0]]], dtype=torch.bool)
            logits = parameter.view(1, 1, 1, 5).expand(1, 1, 2, 5)
            outputs = DSparkForwardOutput(
                logits,
                torch.tensor([[[1, 3]]]),
                mask,
                mask.any(-1),
                aligned_target_logits=torch.tensor([0.2, 0.8, -0.3, 0.1, 0.5]).expand_as(logits),
            )
            closure = build_combined_loss_fn(None, args, {}, 2, 8, outputs, config)
            loss, _, log = closure(torch.zeros(1))
            (loss / 2).backward()  # Actual Megatron accumulation contract.
            logs.append(log)
        dist.all_reduce(parameter.grad)
        parameter.grad.div_(2)  # DDP averages gradients.
        namespace = load_functions(
            "vime/backends/megatron_utils/cp_utils.py", {"reduce_train_step_metrics"}, {"dist": dist}
        )
        metrics = namespace["reduce_train_step_metrics"](
            logs, calculate_per_token_loss=False, step_global_batch_size=8, cp_size=1, dp_with_cp_group=None
        )
        if rank == 0:
            torch.save({"grad": parameter.grad, "metrics": metrics}, result_path)
    finally:
        dp_adapter.stop()
        dist.destroy_process_group()


def test_two_rank_gloo_gradients_and_metrics_with_uneven_masks(tmp_path):
    from vime.backends.megatron_utils.dspark.common import DSparkConfig, DSparkForwardOutput

    result_path = tmp_path / "result.pt"
    torch.multiprocessing.spawn(
        _distributed_loss_worker, args=((tmp_path / "rendezvous").as_uri(), str(result_path)), nprocs=2, join=True
    )
    actual = torch.load(result_path, weights_only=True)
    parameter = torch.tensor([0.3, -0.7, 0.1, 0.9, -0.2], requires_grad=True)
    config = DSparkConfig(block_size=2, confidence_head_alpha=0)
    expected_metrics = {}
    for mask in (torch.tensor([[[1, 1]], [[1, 0]]]), torch.tensor([[[1, 0]], [[0, 0]]])):
        logits = parameter.view(1, 1, 1, 5).expand(2, 1, 2, 5)
        outputs = DSparkForwardOutput(
            logits,
            torch.tensor([[[1, 3]]]).expand(2, 1, 2),
            mask.bool(),
            mask.any(-1),
            aligned_target_logits=torch.tensor([0.2, 0.8, -0.3, 0.1, 0.5]).expand_as(logits),
        )
        loss, metrics = compute_dspark_loss(outputs=outputs, config=config)
        (loss / 2).backward()
        for name, value in metrics.items():
            expected_metrics[name] = expected_metrics.get(name, 0.0) + value / 2
    torch.testing.assert_close(actual["grad"], parameter.grad, rtol=1e-5, atol=1e-7)
    assert actual["metrics"] == pytest.approx(expected_metrics)


def test_bfloat16_training_step_and_teacher_dtype(monkeypatch):
    args = args_for_training(freeze=True)
    policy = provide(args).to(torch.bfloat16)
    _, outputs, _ = forward(policy, args, make_batch())
    assert outputs.aligned_target_logits.dtype == torch.bfloat16
    policy.forward_stages.clear()
    optimizer, metrics, _ = run_train_step(args, policy, [make_batch()], monkeypatch)
    assert all(torch.isfinite(grad).all() for grad in optimizer.grads.values())
    assert math.isfinite(metrics["dspark/total_loss"])


def test_critic_training_does_not_run_actor_draft(monkeypatch):
    args = args_for_training(freeze=True)
    args.loss_type = "value_loss"
    policy = provide(args, role="critic")
    _, metrics, calls = run_train_step(args, policy, [make_batch()], monkeypatch)
    assert calls["policy_loss"] == 1
    assert "dspark/total_loss" not in metrics

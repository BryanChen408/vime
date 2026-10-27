"""CPU storage and checkpoint contract tests; no NPU kernels or services."""

import sys
import types
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from vime.backends.megatron_utils.dspark.checkpoint import (
    dspark_checkpoint_context,
    validate_draft_config,
    validate_draft_metadata,
)
from vime.backends.megatron_utils.dspark.common import DSparkConfig
from vime.backends.megatron_utils.dspark.export import export_dspark_actor_weights
from vime.backends.megatron_utils.dspark.lifecycle import DSparkTensorBackuper
from vime.backends.megatron_utils.dspark.modeling import DSparkModel
from vime.utils.npu_weight_offloader import NPUWeightOffloader

NUM_GPUS = 0
pytestmark = pytest.mark.unit


def make_policy():
    model = nn.Module()
    model.embedding = nn.Embedding(8, 4)
    model.output_layer = nn.Linear(4, 8, bias=False)
    for p in model.parameters():
        p.requires_grad_(False)
    model.draft_model = DSparkModel(
        DSparkConfig(
            block_size=2,
            num_draft_layers=1,
            target_layer_ids=(0,),
            mask_token_id=6,
            num_anchors=2,
            markov_rank=2,
            hidden_size=4,
            vocab_size=8,
            org_vocab_size=8,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=2,
            intermediate_size=8,
        )
    )
    model.draft_model.set_embedding_head_trainable(False)
    return model


@pytest.fixture(autouse=True)
def cpu_adapters(monkeypatch):
    original_empty = torch.empty_like
    monkeypatch.setattr(
        torch, "empty_like", lambda *a, **kw: original_empty(*a, **{k: v for k, v in kw.items() if k != "pin_memory"})
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(empty_cache=lambda: None), raising=False)
    utils = types.ModuleType("megatron.core.utils")
    utils.unwrap_model = lambda m: m
    monkeypatch.setitem(sys.modules, "megatron.core.utils", utils)
    common = types.ModuleType("vime.backends.megatron_utils.update_weight.common")
    common.named_params_and_buffers = lambda args, models, **kw: (
        ("module.module." + n, p) for n, p in models[0].named_parameters()
    )
    monkeypatch.setitem(sys.modules, common.__name__, common)


def backuper_for(model):
    return DSparkTensorBackuper(lambda: (("module.module." + n, p) for n, p in model.named_parameters()))


def train_step(model, opt):
    opt.zero_grad()
    loss = sum(p.square().mean() for p in model.parameters() if p.requires_grad)
    loss.backward()
    opt.step()


def test_two_rounds_flat_and_frozen_offload_preserve_optimizer_and_export_latest():
    torch.manual_seed(5)
    model = make_policy()
    trainable = [p for p in model.parameters() if p.requires_grad]
    flat = torch.cat([p.detach().reshape(-1) for p in trainable])
    offset = 0
    for p in trainable:
        p.data = flat[offset : offset + p.numel()].view_as(p)
        offset += p.numel()
    buffer = SimpleNamespace(param_data=flat, grad_data=torch.zeros_like(flat))
    # Real tensors/views, only the DDP wrapper layout is represented by a small facade.
    wrapper = SimpleNamespace(buffers=[buffer], expert_parallel_buffers=[], parameters=model.parameters)
    opt = torch.optim.Adam(trainable, lr=0.01)
    backup = backuper_for(model)
    offloader = NPUWeightOffloader(
        release_param_buffer=True, release_unbuffered_params=True, param_restorer=lambda: backup.restore("actor")
    )
    identities = {n: (id(p), p.untyped_storage()._cdata) for n, p in model.named_parameters()}
    original_policy = model.embedding.weight.detach().clone()
    previous = None
    for round_id in range(2):
        train_step(model, opt)
        expected = {n: p.detach().clone() for n, p in model.named_parameters()}
        optimizer_state = {id(p): {k: v.clone() for k, v in state.items()} for p, state in opt.state.items()}
        backup.backup("actor")
        offloader.offload(wrapper, verbose=False)
        assert all(p.untyped_storage().nbytes() == 0 for p in model.parameters())
        exported = dict(export_dspark_actor_weights(SimpleNamespace(), [model], backup.get("actor")))
        for n, p in exported.items():
            torch.testing.assert_close(p, expected["draft_model." + n])
        if previous is not None:
            assert not torch.equal(previous, exported["fc.weight"])
        previous = exported["fc.weight"].clone()
        assert all(p.untyped_storage().nbytes() == 0 for p in model.parameters())
        offloader.onload(wrapper, verbose=False)
        for n, p in model.named_parameters():
            assert (id(p), p.untyped_storage()._cdata) == identities[n]
            torch.testing.assert_close(p, expected[n])
        for p, state in opt.state.items():
            for k, v in state.items():
                torch.testing.assert_close(v, optimizer_state[id(p)][k])
        torch.testing.assert_close(model.embedding.weight, original_policy)
        assert not torch.count_nonzero(buffer.grad_data)
        assert opt.state[trainable[0]]["step"] == round_id + 1


def test_reference_and_old_policy_tags_do_not_snapshot_or_replace_draft():
    model = make_policy()
    backup = backuper_for(model)
    backup.backup("actor")
    with torch.no_grad():
        model.embedding.weight.add_(20)
    backup.backup("ref")
    backup.backup("old_actor")
    backup.backup("rollout_actor")
    with torch.no_grad():
        model.draft_model.fc.weight.add_(10)
    latest = model.draft_model.fc.weight.detach().clone()
    backup.backup("actor")
    for tag in ("ref", "old_actor", "rollout_actor", "actor"):
        backup.restore(tag)
        torch.testing.assert_close(model.draft_model.fc.weight, latest)
    backup.copy(src_tag="actor", dst_tag="old_actor")
    assert backup.draft.backup_tags == ["actor"]
    assert not any("draft_model" in n for n in backup.get("ref"))


def test_missing_snapshot_does_not_fall_back_to_live_weights():
    model = make_policy()
    with pytest.raises(RuntimeError, match="actor snapshot"):
        export_dspark_actor_weights(SimpleNamespace(), [model], {})


def metadata_for(draft):
    return {
        "draft_model." + n: SimpleNamespace(global_shape=p.shape, dtype=p.dtype) for n, p in draft.named_parameters()
    }


def install_checkpoint_stubs(monkeypatch, metadata):
    core = types.ModuleType("megatron.core")
    core.dist_checkpointing = SimpleNamespace(
        load_tensors_metadata=lambda path: metadata, load_common_state_dict=lambda path: {"args": SimpleNamespace()}
    )
    native = types.ModuleType("megatron.training.checkpointing")
    native.get_load_checkpoint_path_by_args = lambda args: args.load
    monkeypatch.setitem(sys.modules, "megatron.core", core)
    monkeypatch.setitem(sys.modules, native.__name__, native)


def checkpoint_args(**kw):
    return SimpleNamespace(
        **dict(
            dict(
                ckpt_format="torch_dist",
                load="unused",
                finetune=True,
                dist_ckpt_strictness="raise_all",
                dspark_pretrained_model="pretrained",
            ),
            **kw
        )
    )


@pytest.mark.parametrize("fail", [False, True])
def test_policy_bootstrap_hides_only_draft_and_always_restores_registration(monkeypatch, fail):
    model = make_policy()
    draft = model.draft_model
    ids = [id(p) for p in draft.parameters()]
    install_checkpoint_stubs(monkeypatch, {})
    args = checkpoint_args()
    try:
        with dspark_checkpoint_context([model], args):
            assert not hasattr(model, "draft_model")
            assert not any("draft_model" in n for n in model.state_dict())
            if fail:
                raise RuntimeError("injected")
    except RuntimeError:
        assert fail
    assert model.draft_model is draft
    assert [id(p) for p in draft.parameters()] == ids
    assert args.dist_ckpt_strictness == "raise_all"


def test_resume_requires_complete_compatible_draft(monkeypatch):
    model = make_policy()
    install_checkpoint_stubs(monkeypatch, {})
    with pytest.raises(ValueError, match="finetune"):
        with dspark_checkpoint_context([model], checkpoint_args(finetune=False)):
            pytest.fail("resume must reject policy-only checkpoint")
    metadata = metadata_for(model.draft_model)
    validate_draft_metadata(model.draft_model, metadata)
    del metadata["draft_model.fc.weight"]
    install_checkpoint_stubs(monkeypatch, metadata)
    with pytest.raises(ValueError, match="Incomplete"):
        with dspark_checkpoint_context([model], checkpoint_args(finetune=False)):
            pytest.fail("partial draft accepted")
    metadata = metadata_for(model.draft_model)
    metadata["draft_model.fc.weight"].global_shape = (1,)
    with pytest.raises(ValueError, match="Incompatible"):
        validate_draft_metadata(model.draft_model, metadata)


def test_reference_checkpoint_never_overwrites_live_draft(monkeypatch):
    model = make_policy()
    draft = model.draft_model
    install_checkpoint_stubs(monkeypatch, metadata_for(draft))
    with dspark_checkpoint_context([model], checkpoint_args(), policy_only=True):
        assert not hasattr(model, "draft_model")
    assert model.draft_model is draft
    with dspark_checkpoint_context([model], checkpoint_args(finetune=False)):
        assert model.draft_model is draft


def test_bootstrap_initializes_frozen_heads_from_loaded_policy_only_without_pretrained(monkeypatch):
    model = make_policy()
    install_checkpoint_stubs(monkeypatch, {})
    with dspark_checkpoint_context([model], checkpoint_args(dspark_pretrained_model=None)):
        with torch.no_grad():
            model.embedding.weight.fill_(7)
            model.output_layer.weight.fill_(11)
    torch.testing.assert_close(model.draft_model.embed_tokens.weight, model.embedding.weight)
    torch.testing.assert_close(model.draft_model.lm_head.weight, model.output_layer.weight)
    assert not model.draft_model.embed_tokens.weight.requires_grad


@pytest.mark.parametrize("fail", [False, True])
def test_actor_reference_load_restores_options_even_after_failure(fail):
    import ast
    from pathlib import Path

    source = Path(__file__).resolve().parents[1] / "vime/backends/megatron_utils/actor.py"
    tree = ast.parse(source.read_text())
    actor_class = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "MegatronTrainRayActor")
    method = next(n for n in actor_class.body if isinstance(n, ast.FunctionDef) and n.name == "load_other_checkpoint")
    args = SimpleNamespace(
        load="actor",
        no_load_optim=False,
        no_load_rng=False,
        finetune=False,
        ckpt_step=None,
        ref_ckpt_step=17,
        opd_teacher_ckpt_step=None,
        dspark_enabled=True,
    )
    events = []

    def load(model, opt, scheduler, **kwargs):
        assert args.load == "reference" and args.ckpt_step == 17
        assert args.finetune and args.no_load_optim and kwargs["policy_only"]
        events.append("load")
        if fail:
            raise RuntimeError("injected reference failure")

    namespace = {"load_checkpoint": load}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"), namespace)
    actor = SimpleNamespace(
        args=args, model=[], weights_backuper=SimpleNamespace(backup=events.append), _active_model_tag="actor"
    )
    if fail:
        with pytest.raises(RuntimeError, match="injected"):
            namespace["load_other_checkpoint"](actor, "ref", "reference")
    else:
        namespace["load_other_checkpoint"](actor, "ref", "reference")
    assert args.load == "actor" and args.ckpt_step is None
    assert not args.finetune and not args.no_load_optim and not args.no_load_rng
    assert events == (["load"] if fail else ["load", "ref"])
    assert actor._active_model_tag == ("actor" if fail else "ref")


def test_frozen_shared_storage_is_released_and_restored_once():
    model = nn.Module()
    flat = torch.arange(12.0)
    model.a = nn.Parameter(flat[:6], requires_grad=False)
    model.b = nn.Parameter(flat[6:], requires_grad=False)
    expected = {n: p.clone() for n, p in model.named_parameters()}
    wrapper = SimpleNamespace(buffers=[], expert_parallel_buffers=[], parameters=model.parameters)

    def restore():
        with torch.no_grad():
            for n, p in model.named_parameters():
                p.copy_(expected[n])

    offloader = NPUWeightOffloader(release_param_buffer=True, release_unbuffered_params=True, param_restorer=restore)
    assert offloader.offload(wrapper, verbose=False) == 12 * 4
    assert model.a.untyped_storage().nbytes() == model.b.untyped_storage().nbytes() == 0
    assert offloader.onload(wrapper, verbose=False) == 12 * 4
    for n, p in model.named_parameters():
        torch.testing.assert_close(p, expected[n])


def test_resume_rejects_same_shape_but_different_draft_semantics():
    current = SimpleNamespace(dspark_target_layer_ids=(1, 9), dspark_rotary_base=10000000, dspark_freeze_policy=True)
    saved = SimpleNamespace(dspark_target_layer_ids=[1, 9], dspark_rotary_base=10000000, dspark_freeze_policy=True)
    validate_draft_config(saved, current)
    saved.dspark_target_layer_ids = [1, 8]
    with pytest.raises(ValueError, match="dspark_target_layer_ids"):
        validate_draft_config(saved, current)


def test_resume_checks_draft_attention_metadata():
    saved = SimpleNamespace(dspark_model_config={"num_attention_heads": 2, "head_dim": 2})
    current = SimpleNamespace(dspark_model_config={"num_attention_heads": 1, "head_dim": 4})
    with pytest.raises(ValueError, match="dspark_model_config.num_attention_heads"):
        validate_draft_config(saved, current)

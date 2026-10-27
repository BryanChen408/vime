"""Strict DSpark resume, with scoped policy-only bootstrap/reference loading."""

from contextlib import contextmanager


def draft_owners(models):
    owners = []
    for model in models:
        while hasattr(model, "module"):
            model = model.module
        if getattr(model, "draft_model", None) is not None:
            owners.append(model)
    return owners


def validate_checkpoint_format(args):
    if getattr(args, "ckpt_format", None) != "torch_dist":
        raise ValueError("DSpark training checkpoints currently require --ckpt-format torch_dist")


def validate_draft_metadata(draft, metadata):
    """Reject partial/incompatible resumes before any model or optimizer mutation."""
    expected = {f"draft_model.{name}": param for name, param in draft.named_parameters()}
    actual = {name: tensor for name, tensor in metadata.items() if name.startswith("draft_model.")}
    if set(actual) != set(expected):
        raise ValueError(
            f"Incomplete DSpark checkpoint: missing={sorted(expected.keys() - actual.keys())}, "
            f"unexpected={sorted(actual.keys() - expected.keys())}"
        )
    for name, param in expected.items():
        if tuple(actual[name].global_shape) != tuple(param.shape) or actual[name].dtype != param.dtype:
            raise ValueError(f"Incompatible DSpark checkpoint tensor: {name}")


def validate_draft_config(saved_args, args):
    # Same-shaped parameters can still have incompatible attention/position or
    # feature-layer semantics. Keep the native checkpoint's args as the source.
    for name in (
        "dspark_block_size",
        "dspark_target_layer_ids",
        "dspark_mask_token_id",
        "dspark_rotary_base",
        "dspark_markov_head_type",
        "dspark_disable_confidence_head",
        "dspark_confidence_head_with_markov",
        "dspark_freeze_policy",
    ):
        if not hasattr(args, name):
            continue
        current = getattr(args, name)
        saved = getattr(saved_args, name, object())
        if name == "dspark_target_layer_ids":
            current = tuple(current)
            if isinstance(saved, (tuple, list)):
                saved = tuple(saved)
        if saved != current:
            raise ValueError(f"DSpark checkpoint configuration differs: {name}")
    if hasattr(args, "dspark_model_config"):
        current_metadata = args.dspark_model_config
        saved_metadata = getattr(saved_args, "dspark_model_config", {})
        for name in ("num_attention_heads", "num_key_value_heads", "head_dim", "rms_norm_eps"):
            if current_metadata.get(name) != saved_metadata.get(name):
                raise ValueError(f"DSpark checkpoint configuration differs: dspark_model_config.{name}")


@contextmanager
def dspark_checkpoint_context(models, args, *, policy_only=False):
    owners = draft_owners(models)
    if not owners:
        yield
        return
    validate_checkpoint_format(args)
    if len(owners) != 1:
        raise ValueError("DSpark checkpoint loading currently requires one complete policy chunk")

    from megatron.core import dist_checkpointing
    from megatron.training.checkpointing import get_load_checkpoint_path_by_args

    owner = owners[0]
    draft = owner.draft_model
    checkpoint_path = get_load_checkpoint_path_by_args(args)
    metadata = dist_checkpointing.load_tensors_metadata(checkpoint_path)
    has_draft = any(name.startswith("draft_model.") for name in metadata)
    if not policy_only:
        if has_draft:
            validate_draft_metadata(draft, metadata)
            saved = dist_checkpointing.load_common_state_dict(checkpoint_path)
            validate_draft_config(saved.get("args"), args)
        elif not getattr(args, "finetune", False):
            raise ValueError("Checkpoint has no DSpark draft; use --finetune for a policy-only bootstrap")

    hide_draft = policy_only or not has_draft
    old_strictness = getattr(args, "dist_ckpt_strictness", None)
    had_strictness = hasattr(args, "dist_ckpt_strictness")
    # Missing requested tensors must fail. Extra checkpoint tensors (optimizer or
    # draft on a reference load) are allowed, without globally weakening resumes.
    args.dist_ckpt_strictness = "log_unexpected"
    if hide_draft:
        del owner._modules["draft_model"]
    succeeded = False
    try:
        yield
        succeeded = True
    finally:
        if hide_draft:
            owner.add_module("draft_model", draft)
        if had_strictness:
            args.dist_ckpt_strictness = old_strictness
        else:
            del args.dist_ckpt_strictness

    if succeeded and not policy_only and not has_draft and not args.dspark_pretrained_model:
        # Construction preceded policy checkpoint loading; copy the loaded policy
        # heads now, in place, without rebinding optimizer/DDP parameter objects.
        embedding = getattr(owner.embedding, "word_embeddings", owner.embedding)
        head = getattr(owner, "output_layer", None)
        if getattr(owner, "share_embeddings_and_output_weights", False) or getattr(head, "weight", None) is None:
            head = embedding
        draft.initialize_embeddings_and_head(embed_tokens=embedding, lm_head=head, freeze=True)

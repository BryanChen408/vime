"""DSpark draft model for vime Megatron backend.

Adapted from DeepSpec/deepspec/modeling/dspark/qwen3/modeling.py:Qwen3DSparkModel.

The DSpark draft model is a semi-autoregressive speculative decoding drafter:
    - Parallel backbone (5 decoder layers) produces draft hidden states
    - Markov head adds sequential bias to draft logits
    - Confidence head predicts per-position acceptance probability

Unlike Eagle3 (which uses ModelOpt's EagleModule with Megatron TP support),
DSpark's dual-input attention has no existing Megatron implementation, so
this module is replicated on every TP rank and uses plain ``nn.Linear`` + SDPA.

The model is attached as ``policy_chunk.draft_model`` before DDP wrapping,
following the NeMo RL Eagle3 pattern.
"""

import logging

import torch
import torch.nn.functional as F
from torch import nn

from .attention import DSparkParallelAttention
from .common import (
    VOCAB_PARAMETER_NAMES,
    AcceptRatePredictor,
    DSparkConfig,
    DSparkForwardOutput,
    build_eval_mask,
    create_dspark_attention_mask,
    create_noise_embed,
    create_position_ids,
    sample_anchor_positions,
)
from .markov_head import build_markov_head

logger = logging.getLogger(__name__)


def _all_gather_vocab_weight(weight: torch.Tensor) -> torch.Tensor:
    """All-gather a TP-sharded vocab weight along dim=0.

    Megatron's VocabParallelEmbedding shards the vocab dimension across TP
    ranks. Each rank holds [vocab_size // TP, hidden_size]. This function
    collects the full [padded_vocab_size, hidden_size] tensor on every rank.

    Returns the original weight if all-gather fails (e.g., TP group not
    accessible); callers should handle shape mismatch as a fallback.
    """
    import torch.distributed as dist

    if not dist.is_initialized():
        return weight

    tp_group = None
    for module_path, func_name in [
        ("megatron.core.tensor_parallel", "get_tensor_model_parallel_group"),
        ("megatron.core.parallel_state", "get_tensor_model_parallel_group"),
    ]:
        try:
            module = __import__(module_path, fromlist=[func_name])
            tp_group = getattr(module, func_name)()
            break
        except (ImportError, AttributeError, RuntimeError):
            continue

    if tp_group is None:
        return weight

    try:
        world_size = dist.get_world_size(group=tp_group)
    except (RuntimeError, ValueError):
        return weight

    if world_size <= 1:
        return weight

    tensor_list = [torch.empty_like(weight) for _ in range(world_size)]
    dist.all_gather(tensor_list, weight.contiguous().detach(), group=tp_group)
    return torch.cat(tensor_list, dim=0).detach()


class DSparkRMSNorm(nn.Module):
    """RMSNorm matching Qwen3's normalization."""

    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.eps)
        return self.weight * hidden_states.to(input_dtype)


class DSparkMLP(nn.Module):
    """SwiGLU MLP matching Qwen3."""

    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DSparkDecoderLayer(nn.Module):
    """One DSpark decoder layer with dual-input attention + SwiGLU MLP."""

    def __init__(self, config: DSparkConfig):
        super().__init__()
        self.self_attn = DSparkParallelAttention(
            hidden_size=config.hidden_size,
            num_attention_heads=config.num_attention_heads,
            num_key_value_heads=config.num_key_value_heads,
            head_dim=config.head_dim,
            attention_bias=False,
            rms_norm_eps=config.rms_norm_eps,
            rotary_base=config.rotary_base,
        )
        self.mlp = DSparkMLP(
            hidden_size=config.hidden_size,
            intermediate_size=_compute_intermediate_size(config),
        )
        self.input_layernorm = DSparkRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = DSparkRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        target_hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(
            hidden_states=hidden_states,
            target_hidden_states=target_hidden_states,
            position_ids=position_ids,
            attention_mask=attention_mask,
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        return residual + hidden_states


def _compute_intermediate_size(config: DSparkConfig) -> int:
    """Compute MLP intermediate size from config.

    For Qwen3 models, intermediate_size is typically ~2.75x hidden_size.
    This can be overridden by setting ``intermediate_size`` on the config.
    """
    if hasattr(config, "intermediate_size") and config.intermediate_size > 0:
        return config.intermediate_size
    # Qwen3-4B/8B: hidden=2560/4096, intermediate=6912/12288
    # Ratio ~2.7. Use a multiple of 256 for efficiency.
    raw = int(config.hidden_size * 2.75)
    return ((raw + 255) // 256) * 256


class DSparkModel(nn.Module):
    """DSpark draft model: parallel backbone + Markov head + confidence head.

    This is a plain ``nn.Module`` attached as ``policy_chunk.draft_model`` and
    replicated on every TP rank. DDP wrapping on the parent policy chunk still
    covers its parameters.

    Structure:
        - embed_tokens: shared from policy (frozen by default)
        - layers: ``num_draft_layers`` DSparkDecoderLayer
        - norm: final RMSNorm
        - fc: projection from [num_target_layers * hidden] -> hidden
        - hidden_norm: RMSNorm on target hidden states before fc
        - lm_head: shared from policy (frozen by default)
        - markov_head: vanilla/gated/rnn (default vanilla, rank=256)
        - confidence_head: AcceptRatePredictor
    """

    def __init__(self, config: DSparkConfig):
        super().__init__()
        self.config = config
        self.target_layer_ids = list(config.target_layer_ids)
        self.block_size = config.block_size
        self.mask_token_id = config.mask_token_id
        self.num_anchors = config.num_anchors

        # Embedding and LM head — will be shared from policy via initialize_embeddings_and_head
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # Backbone
        self.layers = nn.ModuleList([DSparkDecoderLayer(config) for _ in range(config.num_draft_layers)])
        self.norm = DSparkRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        # FC projection: [num_target_layers * hidden] -> hidden
        self.fc = nn.Linear(
            len(self.target_layer_ids) * config.hidden_size,
            config.hidden_size,
            bias=False,
        )
        self.hidden_norm = DSparkRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        # Markov head
        self.markov_head = build_markov_head(config)

        # Confidence head
        self.enable_confidence_head = config.enable_confidence_head
        self.confidence_head_with_markov = config.confidence_head_with_markov
        self.confidence_head = None
        if self.enable_confidence_head:
            input_dim = config.hidden_size
            if self.confidence_head_with_markov:
                input_dim += config.markov_rank
            self.confidence_head = AcceptRatePredictor(input_dim=input_dim)

    def initialize_embeddings_and_head(
        self,
        *,
        embed_tokens: nn.Module,
        lm_head: nn.Module,
        freeze: bool = True,
    ):
        """Copy policy's embedding and lm_head weights to DSpark (shared).

        When policy uses TP>1, Megatron's VocabParallelEmbedding shards
        the vocab dimension across TP ranks. We all-gather to reconstruct
        the full vocab embedding for the replicated DSpark model.
        """
        embed_weight = embed_tokens.weight.detach()
        lm_head_weight = lm_head.weight.detach()

        # All-gather if policy embedding is TP-sharded
        if embed_weight.shape != self.embed_tokens.weight.shape:
            embed_weight = _all_gather_vocab_weight(embed_weight)
        if lm_head_weight.shape != self.lm_head.weight.shape:
            lm_head_weight = _all_gather_vocab_weight(lm_head_weight)

        if embed_weight.shape != self.embed_tokens.weight.shape or lm_head_weight.shape != self.lm_head.weight.shape:
            raise ValueError("DSpark requires complete policy embedding/head weights with matching padded vocabulary")
        with torch.no_grad():
            self.embed_tokens.weight.copy_(embed_weight)
            self.lm_head.weight.copy_(lm_head_weight)

        if freeze:
            self.set_embedding_head_trainable(False)

    def load_pretrained_weights(self, path: str):
        """Load pre-trained DSpark weights from safetensors file.

        Loads ALL parameters including embed_tokens and lm_head.
        The pre-trained DSpark checkpoint has untied embeddings
        (tie_word_embeddings=false), so its lm_head is very different
        from the policy's tied lm_head. Using the policy's lm_head
        would produce random predictions (CE loss ~11.0).
        """
        from safetensors import safe_open

        parameters = dict(self.named_parameters())
        with safe_open(path, framework="pt", device="cpu") as checkpoint:
            keys = set(checkpoint.keys())
            ignored = (
                {key for key in keys if key.startswith("confidence_head.")} if self.confidence_head is None else set()
            )
            missing = parameters.keys() - keys
            unexpected = keys - parameters.keys() - ignored
            errors = []
            if missing or unexpected:
                errors.append(f"missing={sorted(missing)}, unexpected={sorted(unexpected)}")
            for name, param in parameters.items():
                if name not in keys:
                    continue
                shape = tuple(checkpoint.get_slice(name).get_shape())
                padded = (
                    name in VOCAB_PARAMETER_NAMES
                    and shape == (self.config.org_vocab_size, *param.shape[1:])
                    and 0 < self.config.org_vocab_size < self.config.vocab_size
                )
                if shape != tuple(param.shape) and not padded:
                    errors.append(f"{name}: checkpoint {shape}, model {tuple(param.shape)}")
            if errors:
                raise ValueError("Incompatible DSpark checkpoint: " + "; ".join(errors))
            # Validate every shape before changing any parameter; read one tensor at a time.
            with torch.no_grad():
                for name, param in parameters.items():
                    tensor = checkpoint.get_tensor(name)
                    if tensor.shape != param.shape:
                        param.zero_()
                        param[: tensor.shape[0]].copy_(tensor)
                    else:
                        param.copy_(tensor)
        logger.info("[DSpark] Loaded %d parameters from %s", len(parameters), path)

    def set_embedding_head_trainable(self, trainable: bool):
        self.embed_tokens.requires_grad_(trainable)
        self.lm_head.requires_grad_(trainable)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.lm_head(hidden_states)

    def predict_confidence_step(
        self,
        hidden_states: torch.Tensor,
        prev_token_ids: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Compute confidence predictions for each position.

        Args:
            hidden_states: [bsz, num_blocks, block_size, hidden]
            prev_token_ids: [bsz, num_blocks, block_size] (needed if confidence_head_with_markov)
        Returns:
            [bsz, num_blocks, block_size] or None
        """
        if self.confidence_head is None:
            return None
        if self.confidence_head_with_markov:
            assert self.markov_head is not None
            assert prev_token_ids is not None
            prev_embeddings = self.markov_head.get_prev_embeddings(prev_token_ids).to(dtype=hidden_states.dtype)
            features = torch.cat([hidden_states, prev_embeddings], dim=-1)
            return self.confidence_head(features).float()
        return self.confidence_head(hidden_states).float()

    def forward(
        self,
        input_ids: torch.Tensor,
        target_hidden_states: torch.Tensor,
        loss_mask: torch.Tensor,
        target_last_hidden_states: torch.Tensor | None = None,
        target_lm_head_weight: torch.Tensor | None = None,
        target_lm_head_bias: torch.Tensor | None = None,
    ) -> DSparkForwardOutput:
        """DSpark training forward.

        Args:
            input_ids: [bsz, seq_len] token ids from policy
            target_hidden_states: [bsz, seq_len, num_target_layers * hidden]
                Concatenated hidden states from policy's target_layer_ids.
            loss_mask: [bsz, seq_len] loss mask (1 for supervised tokens)
            target_last_hidden_states: [bsz, seq_len, hidden] (optional)
                Policy decoder output AFTER its final norm, for L_tv/L_conf.
            target_lm_head_weight: actual policy output weight (including tied embeddings).
                Required with target_last_hidden_states; never use the draft head as teacher.
            target_lm_head_bias: optional policy output bias.
        Returns:
            DSparkForwardOutput
        """
        bsz, seq_len = input_ids.shape
        if seq_len == 0:
            raise ValueError("DSpark requires a nonempty input sequence")
        device = input_ids.device
        vocab_size = self.config.org_vocab_size or self.config.vocab_size
        if target_last_hidden_states is not None and target_lm_head_weight is None:
            raise ValueError("DSpark teacher logits require the actual policy output head weight")

        # 1. Sample anchor positions
        anchor_positions, block_keep_mask = sample_anchor_positions(
            seq_len=seq_len,
            loss_mask=loss_mask,
            num_anchors=self.num_anchors,
            device=device,
        )

        # 2. Create noise embedding (draft input)
        noise_embedding = create_noise_embed(
            self.embed_tokens,
            input_ids,
            anchor_positions,
            block_keep_mask,
            mask_token_id=self.mask_token_id,
            block_size=self.block_size,
        )

        # 3. Position ids: context + draft
        context_position_ids = torch.arange(seq_len, device=device).unsqueeze(0).expand(bsz, -1)
        draft_position_ids = create_position_ids(anchor_positions, self.block_size)
        full_position_ids = torch.cat([context_position_ids, draft_position_ids], dim=1)

        # 4. Project target hidden states
        # Detach: prevent DSpark loss gradient from flowing back through the
        # policy model. The draft model learns to predict the target, not
        # the other way around.
        target_hidden_projected = self.hidden_norm(self.fc(target_hidden_states.detach()))

        # 5. Build attention mask
        attn_mask = create_dspark_attention_mask(
            anchor_positions=anchor_positions,
            block_keep_mask=block_keep_mask,
            seq_len=seq_len,
            block_size=self.block_size,
            device=device,
            dtype=noise_embedding.dtype,
        )  # [bsz, 1, q_len, ctx_len + q_len]

        # 6. Backbone forward
        hidden_states = noise_embedding  # [bsz, q_len, hidden]
        # Position ids for rotary: need [bsz, ctx_len + q_len]
        # The rotary is applied to K which spans ctx_len + q_len
        for layer in self.layers:
            hidden_states = layer(
                hidden_states=hidden_states,
                target_hidden_states=target_hidden_projected,
                position_ids=full_position_ids,
                attention_mask=attn_mask,
            )
        output_hidden = self.norm(hidden_states)  # [bsz, q_len, hidden]

        # 7. Reshape to [bsz, num_blocks, block_size, hidden]
        num_blocks = anchor_positions.size(1)
        output_hidden_4d = output_hidden.reshape(bsz, num_blocks, self.block_size, -1)

        # 8. Compute target ids (labels for CE loss)
        label_offsets = torch.arange(1, self.block_size + 1, device=device).view(1, 1, -1)  # [1, 1, block_size]
        label_indices = anchor_positions.unsqueeze(-1) + label_offsets  # [bsz, num_blocks, block_size]
        safe_label_indices = label_indices.clamp(max=seq_len - 1)
        safe_label_indices = torch.where(
            block_keep_mask.unsqueeze(-1),
            safe_label_indices,
            torch.zeros_like(safe_label_indices),
        )
        target_ids = torch.gather(
            input_ids.unsqueeze(1).expand(-1, anchor_positions.size(1), -1),
            2,
            safe_label_indices,
        )  # [bsz, num_blocks, block_size]

        # 9. Compute aligned target logits (for L_tv / L_conf)
        aligned_target_logits = None
        if target_last_hidden_states is not None:
            target_pred_indices = (safe_label_indices - 1).clamp(min=0)
            aligned_target_hidden = torch.gather(
                target_last_hidden_states.unsqueeze(1).expand(-1, anchor_positions.size(1), -1, -1),
                2,
                target_pred_indices.unsqueeze(-1).expand(-1, -1, -1, target_last_hidden_states.size(-1)),
            )  # [bsz, num_blocks, block_size, hidden]
            # Only materialize teacher logits at sampled prediction positions.
            # Neither the normalized policy hidden states nor its head receives draft gradients.
            with torch.no_grad():
                aligned_target_logits = F.linear(
                    aligned_target_hidden.detach(),
                    target_lm_head_weight.detach()[:vocab_size],
                    target_lm_head_bias.detach()[:vocab_size] if target_lm_head_bias is not None else None,
                )

        # 10. Build eval mask
        eval_mask = build_eval_mask(
            seq_len=seq_len,
            loss_mask=loss_mask,
            label_indices=label_indices,
            safe_label_indices=safe_label_indices,
            block_keep_mask=block_keep_mask,
        )  # [bsz, num_blocks, block_size] bool

        # 11. Compute draft logits
        anchor_token_ids = torch.gather(input_ids, 1, anchor_positions)  # [bsz, num_blocks]
        prev_token_ids = torch.cat(
            [anchor_token_ids.unsqueeze(-1), target_ids[:, :, :-1]],
            dim=-1,
        )  # [bsz, num_blocks, block_size]

        draft_logits = self.compute_logits(output_hidden).reshape(
            bsz, num_blocks, self.block_size, -1
        )  # [bsz, num_blocks, block_size, vocab]

        # 12. Apply Markov head bias
        if self.markov_head is not None:
            draft_logits = self.markov_head.apply_block_logits(
                draft_logits,
                token_ids=prev_token_ids,
                hidden_states=output_hidden_4d,
            )

        # 13. Confidence prediction
        confidence_pred = None
        if self.confidence_head is not None:
            confidence_pred = self.predict_confidence_step(
                output_hidden_4d, prev_token_ids
            )  # [bsz, num_blocks, block_size]

        return DSparkForwardOutput(
            draft_logits=draft_logits[..., :vocab_size],
            target_ids=target_ids,
            eval_mask=eval_mask,
            block_keep_mask=block_keep_mask,
            confidence_pred=confidence_pred,
            aligned_target_logits=aligned_target_logits,
        )


def build_dspark_model(
    dspark_config: DSparkConfig,
    policy_embed_tokens: nn.Module,
    policy_lm_head: nn.Module,
    pretrained_model_path: str | None = None,
) -> DSparkModel:
    """Build a DSpark draft model and initialize shared weights from policy.

    Args:
        dspark_config: DSparkConfig with model dims populated
        policy_embed_tokens: policy's embedding layer (for weight sharing)
        policy_lm_head: policy's lm_head layer (for weight sharing)
        pretrained_model_path: Optional path to pre-trained DSpark safetensors
            file. If provided, backbone weights are loaded from this file
            instead of random init, including its embed_tokens/lm_head. Without
            this file, policy-only bootstrap refreshes the frozen heads after
            loading the policy checkpoint.
    Returns:
        DSparkModel (not yet attached to policy chunk)
    """
    model = DSparkModel(dspark_config)
    model.initialize_embeddings_and_head(
        embed_tokens=policy_embed_tokens,
        lm_head=policy_lm_head,
        freeze=True,
    )
    if pretrained_model_path is not None:
        model.load_pretrained_weights(pretrained_model_path)
    logger.info(
        "[DSpark] Built DSpark draft model: %d layers, block_size=%d, "
        "target_layer_ids=%s, markov_rank=%d, confidence=%s, "
        "intermediate_size=%d, pretrained=%s",
        dspark_config.num_draft_layers,
        dspark_config.block_size,
        dspark_config.target_layer_ids,
        dspark_config.markov_rank,
        dspark_config.enable_confidence_head,
        _compute_intermediate_size(dspark_config),
        pretrained_model_path is not None,
    )
    return model


def build_dspark_config(args, config) -> DSparkConfig:
    """Resolve draft dimensions independently of the policy attention/MLP config."""
    metadata = getattr(args, "dspark_model_config", {})
    return DSparkConfig(
        block_size=args.dspark_block_size,
        num_draft_layers=args.dspark_num_draft_layers,
        target_layer_ids=args.dspark_target_layer_ids,
        mask_token_id=args.dspark_mask_token_id,
        num_anchors=args.dspark_num_anchors,
        markov_rank=args.dspark_markov_rank,
        markov_head_type=args.dspark_markov_head_type,
        enable_confidence_head=not args.dspark_disable_confidence_head,
        confidence_head_with_markov=getattr(args, "dspark_confidence_head_with_markov", True),
        ce_loss_alpha=args.dspark_ce_loss_alpha,
        l1_loss_alpha=args.dspark_l1_loss_alpha,
        confidence_head_alpha=args.dspark_confidence_head_alpha,
        loss_decay_gamma=args.dspark_loss_decay_gamma,
        draft_loss_weight=args.dspark_draft_loss_weight,
        hidden_size=config.hidden_size,
        vocab_size=args.padded_vocab_size,
        org_vocab_size=args.vocab_size,
        num_attention_heads=metadata.get("num_attention_heads", config.num_attention_heads),
        num_key_value_heads=metadata.get(
            "num_key_value_heads", getattr(config, "num_query_groups", None) or config.num_attention_heads
        ),
        head_dim=metadata.get(
            "head_dim", getattr(config, "kv_channels", None) or config.hidden_size // config.num_attention_heads
        ),
        rms_norm_eps=metadata.get("rms_norm_eps", getattr(config, "layernorm_epsilon", 1e-6)),
        rotary_base=args.dspark_rotary_base,
        intermediate_size=args.dspark_intermediate_size,
    )


def attach_dspark_model(model, args, config) -> None:
    from .common import validate_target_layer_ids

    dspark_config = build_dspark_config(args, config)
    if not hasattr(model, "decoder") or not hasattr(model.decoder, "layers"):
        raise ValueError("DSpark requires a policy with decoder.layers")
    validate_target_layer_ids(dspark_config.target_layer_ids, len(model.decoder.layers))
    if getattr(model, "draft_model", None) is not None:
        raise ValueError("DSpark draft is already attached")
    policy_embed = getattr(model.embedding, "word_embeddings", model.embedding)
    policy_lm_head = getattr(model, "output_layer", None)
    if (
        getattr(model, "share_embeddings_and_output_weights", False)
        or policy_lm_head is None
        or getattr(policy_lm_head, "weight", None) is None
    ):
        policy_lm_head = policy_embed
    model.draft_model = build_dspark_model(
        dspark_config,
        policy_embed,
        policy_lm_head,
        args.dspark_pretrained_model,
    )
    # Custom providers may already allocate policy on device/in low precision.
    model.draft_model.to(device=policy_embed.weight.device, dtype=policy_embed.weight.dtype)
    for param in model.draft_model.parameters():
        param.grad_norm_group = "dspark"

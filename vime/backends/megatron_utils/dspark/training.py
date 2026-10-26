"""Bridge vime's packed rollout batches to independent DSpark training sequences."""

import torch
from torch.nn.utils.rnn import pad_sequence


def policy_output_head(policy):
    """Return the actual full policy output weight and bias for TP=1."""
    head = policy.output_layer
    if getattr(policy, "share_embeddings_and_output_weights", False):
        weight = policy.shared_embedding_or_output_weight()
    else:
        weight = head.weight
    if weight is None:
        raise ValueError("DSpark teacher requires a materialized policy output head")
    return weight, getattr(head, "bias", None)


def make_dspark_batch(batch, target_hidden_states, normalized_hidden_states):
    """Undo THD concatenation/BSHD padding and use label-token supervision.

    full_loss_masks belongs to policy prediction positions and must not be
    passed to DSpark. Reconstruct token-aligned masks from original response
    masks. Each sample has its own context, anchors and reset RoPE positions.
    """
    tokens = batch["tokens"]
    lengths = [int(length) for length in batch["total_lengths"]]
    if not lengths or any(length <= 0 for length in lengths):
        raise ValueError("DSpark requires nonempty training samples")
    hidden = target_hidden_states.transpose(0, 1).contiguous()
    normalized = normalized_hidden_states.transpose(0, 1).contiguous()
    if hidden.shape[:2] != tokens.shape or normalized.shape[:2] != tokens.shape:
        raise ValueError("DSpark expects full sequence hidden states (TP=PP=CP=1)")
    packed = batch.get("packed_seq_params")
    if packed is not None:
        if tokens.shape[0] != 1:
            raise ValueError("THD DSpark batches require one concatenated token stream")
        # Require the exact leading-zero offsets produced by get_batch at CP=1.
        offsets = [0]
        for length in lengths:
            offsets.append(offsets[-1] + length)
        cu = getattr(packed, "cu_seqlens_gdn", packed.cu_seqlens_q).tolist()
        if cu[: len(offsets)] != offsets or offsets[-1] > tokens.shape[1]:
            raise ValueError("DSpark packed offsets do not match original sample lengths")
        token_rows = [tokens[0, start:end] for start, end in zip(offsets[:-1], offsets[1:], strict=True)]
        hidden_rows = [hidden[0, start:end] for start, end in zip(offsets[:-1], offsets[1:], strict=True)]
        normalized_rows = [normalized[0, start:end] for start, end in zip(offsets[:-1], offsets[1:], strict=True)]
    else:
        if tokens.shape[0] != len(lengths) or max(lengths) > tokens.shape[1]:
            raise ValueError("DSpark BSHD dimensions do not match original sample lengths")
        token_rows = [row[:length] for row, length in zip(tokens, lengths, strict=True)]
        hidden_rows = [row[:length] for row, length in zip(hidden, lengths, strict=True)]
        normalized_rows = [row[:length] for row, length in zip(normalized, lengths, strict=True)]
    masks = []
    for length, response_length, response_mask in zip(
        lengths, batch["response_lengths"], batch["loss_masks"], strict=True
    ):
        response_length = int(response_length)
        if not 0 <= response_length <= length or response_mask.numel() != response_length:
            raise ValueError("Invalid DSpark response length or response mask")
        mask = torch.zeros(length, device=tokens.device, dtype=torch.float32)
        if response_length:
            mask[length - response_length :] = response_mask.to(device=tokens.device, dtype=mask.dtype)
        masks.append(mask)
    return {
        "input_ids": pad_sequence(token_rows, batch_first=True),
        "target_hidden_states": pad_sequence(hidden_rows, batch_first=True),
        "loss_mask": pad_sequence(masks, batch_first=True),
        "target_last_hidden_states": pad_sequence(normalized_rows, batch_first=True),
    }

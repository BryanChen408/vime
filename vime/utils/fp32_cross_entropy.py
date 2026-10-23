"""Megatron CE with its original forward and no intermediate BF16 gradient cast.

Keep this adapter local to Vime: other Megatron users retain their original
behavior. The only intended numerical change is removal of the CE branch's BF16
rounding before autograd combines it with the entropy gradient.
This matches Slime #2158 (2b0c9459)'s FP32 backward precision, without
introducing its fused logprob/entropy forward into this existing path.
"""

from megatron.core.fusions.fused_cross_entropy import _VocabParallelCrossEntropy
from megatron.core.jit import jit_fuser
from megatron.core.tensor_parallel.cross_entropy import VocabParallelCrossEntropy


@jit_fuser
def _calculate_gradients_fp32(softmax, grad_output, target_mask, masked_target_1d):
    grad_2d, arange_1d, softmax_update, grad_input = (
        VocabParallelCrossEntropy.prepare_gradient_calculation_operands(softmax, target_mask)
    )
    return VocabParallelCrossEntropy.calculate_gradients(
        grad_2d, arange_1d, masked_target_1d, softmax_update, grad_input, grad_output
    )


class _FP32VocabParallelCrossEntropy(_VocabParallelCrossEntropy):
    # Inherit Megatron's forward verbatim, including TP collectives and saved tensors.
    @staticmethod
    def backward(ctx, grad_output):
        softmax, target_mask, masked_target_1d = ctx.saved_tensors
        grad_input = _calculate_gradients_fp32(softmax, grad_output, target_mask, masked_target_1d)
        return grad_input, None, None


def fp32_vocab_parallel_cross_entropy(logits, tokens, process_group):
    return _FP32VocabParallelCrossEntropy.apply(logits, tokens, process_group)

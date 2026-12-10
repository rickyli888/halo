"""Liger's fused linear cross-entropy for a frozen head whose vocabulary is off a multiple of 8, where a bf16 GEMM runs
about five times slower: each GEMM runs as two, the rows up to the last multiple of 8 and the few past it. Only the
supervised rows reach the head."""

from __future__ import annotations

import torch
import triton
from liger_kernel.ops.cross_entropy import MAX_FUSED_SIZE, liger_cross_entropy_kernel
from torch.autograd.function import once_differentiable

from halo.kernels.logprobs import LABEL_IGNORE_INDEX, logit_chunk_rows

_GEMM_ALIGNMENT = 8


def supports_frozen_head_loss(hidden: torch.Tensor, weight: torch.Tensor) -> bool:
    """Whether ``weight`` is a frozen bf16 head on a GPU whose vocabulary is off a multiple of 8."""
    return (
        hidden.is_cuda
        and hidden.dtype == weight.dtype == torch.bfloat16
        and type(weight) in (torch.Tensor, torch.nn.Parameter)
        and not weight.requires_grad
        and weight.shape[0] % _GEMM_ALIGNMENT != 0
    )


class _FrozenHeadLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, targets, softcap):
        supervised = (targets != LABEL_IGNORE_INDEX).nonzero().squeeze(-1)
        states, targets = hidden[supervised], targets[supervised]
        rows, vocab_size = states.shape[0], weight.shape[0]
        aligned = vocab_size // _GEMM_ALIGNMENT * _GEMM_ALIGNMENT
        chunk_rows = 1 << (logit_chunk_rows(vocab_size).bit_length() - 1)
        plane = states.new_empty(min(rows, chunk_rows), aligned + _GEMM_ALIGNMENT)
        losses = torch.zeros(rows, device=hidden.device)
        hits = torch.zeros(rows, device=hidden.device)
        grad_states = torch.empty_like(states) if hidden.requires_grad else None
        for start in range(0, rows, chunk_rows):
            chunk = slice(start, min(start + chunk_rows, rows))
            chunk_states, chunk_targets = states[chunk], targets[chunk]
            logits = plane[: chunk_targets.shape[0], :vocab_size]
            torch.mm(chunk_states, weight[:aligned].t(), out=logits[:, :aligned])
            torch.mm(chunk_states, weight[aligned:].t(), out=logits[:, aligned:])
            liger_cross_entropy_kernel[(chunk_targets.shape[0],)](
                X_ptr=logits,
                X_stride=plane.shape[1],
                Y_ptr=chunk_targets,
                Y_stride=1,
                weight_ptr=None,
                loss_ptr=losses[chunk],
                z_loss_ptr=None,
                loss_stride=1,
                token_accuracy_ptr=hits[chunk],
                token_accuracy_stride=1,
                predicted_tokens_ptr=None,
                predicted_tokens_stride=0,
                n_cols=vocab_size,
                n_non_ignore=rows,
                sum_non_ignore_weight=rows,
                weight_sum=0.0,
                ignore_index=LABEL_IGNORE_INDEX,
                lse_square_scale=0.0,
                label_smoothing=0.0,
                reduction="mean",
                softcap=softcap,
                RETURN_Z_LOSS=False,
                RETURN_TOKEN_ACCURACY=True,
                RETURN_PREDICTED_TOKENS=False,
                HAS_WEIGHT=False,
                HAS_SOFTCAPPING=softcap is not None,
                HAS_GRADIENTS=grad_states is not None,
                BLOCK_SIZE=min(MAX_FUSED_SIZE, triton.next_power_of_2(vocab_size)),
                num_warps=32,
            )
            if grad_states is not None:
                grad_chunk = grad_states[chunk]
                torch.mm(logits[:, :aligned], weight[:aligned], out=grad_chunk)
                grad_chunk.addmm_(logits[:, aligned:], weight[aligned:])
        if grad_states is not None:
            ctx.save_for_backward(torch.zeros_like(hidden).index_copy_(0, supervised, grad_states))
        token_accuracy = hits.sum() / rows
        ctx.mark_non_differentiable(token_accuracy)
        return losses.sum(), token_accuracy

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_loss, _grad_token_accuracy):
        (grad_hidden,) = ctx.saved_tensors
        return grad_hidden * grad_loss, None, None, None


def frozen_head_loss(
    hidden: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor, softcap: float | None
) -> tuple[torch.Tensor, torch.Tensor]:
    """The mean cross-entropy of ``[rows, H]`` ``hidden`` against ``[rows]`` ``targets`` under the ``[V, H]`` head, each
    fp32 logit softcapped, and the share of supervised rows whose argmax is the target. Reads the supervised count on
    the host."""
    return _FrozenHeadLoss.apply(hidden, weight, targets, softcap)

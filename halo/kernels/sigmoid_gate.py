"""Triton kernels for a sigmoid gate, ``x * sigmoid(logits)`` in fp32 rounded once to ``x``'s dtype, one launch per
direction: Inkling 2's gated attention output. A dtype pair compiles once per element count's divisibility by 16,
which lets a load read 16 bytes at a time."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra import libdevice

_BLOCK = 2048
_NUM_WARPS = 8


@triton.jit
def _gate_terms(x_ptr, logit_ptr, cells, in_cell):
    """``x`` and ``sigmoid(logits)`` in fp32, the sigmoid as torch's ``1 / (1 + exp(-z))``."""
    x = tl.load(x_ptr + cells, mask=in_cell, other=0.0).to(tl.float32)
    logits = tl.load(logit_ptr + cells, mask=in_cell, other=0.0).to(tl.float32)
    one = tl.full([], 1.0, tl.float32)
    return x, tl.math.div_rn(one, one + libdevice.exp(-logits))


@triton.jit
def _forward_kernel(x_ptr, logit_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    cells = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    in_cell = cells < numel
    x, gate = _gate_terms(x_ptr, logit_ptr, cells, in_cell)
    tl.store(out_ptr + cells, (x * gate).to(out_ptr.dtype.element_ty), mask=in_cell)


@triton.jit
def _backward_kernel(x_ptr, logit_ptr, grad_ptr, dx_ptr, dlogit_ptr, numel, BLOCK: tl.constexpr):
    cells = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    in_cell = cells < numel
    x, gate = _gate_terms(x_ptr, logit_ptr, cells, in_cell)
    grad = tl.load(grad_ptr + cells, mask=in_cell, other=0.0).to(tl.float32)
    tl.store(dx_ptr + cells, (grad * gate).to(dx_ptr.dtype.element_ty), mask=in_cell)
    # torch's sigmoid backward, ``g * (1 - y) * y``.
    dlogits = ((grad * x) * (1.0 - gate)) * gate
    tl.store(dlogit_ptr + cells, dlogits.to(dlogit_ptr.dtype.element_ty), mask=in_cell)


class _SigmoidGate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, logits):
        x, logits = x.contiguous(), logits.contiguous()
        out = torch.empty_like(x)
        _forward_kernel[(triton.cdiv(x.numel(), _BLOCK),)](
            x, logits, out, x.numel(), BLOCK=_BLOCK, num_warps=_NUM_WARPS, enable_fp_fusion=False
        )
        ctx.save_for_backward(x, logits)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        x, logits = ctx.saved_tensors
        dx, dlogits = torch.empty_like(x), torch.empty_like(logits)
        _backward_kernel[(triton.cdiv(x.numel(), _BLOCK),)](
            x, logits, grad_out.contiguous(), dx, dlogits, x.numel(), BLOCK=_BLOCK, num_warps=_NUM_WARPS,
            enable_fp_fusion=False,
        )  # fmt: skip
        return dx, dlogits


def sigmoid_gate(x: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
    """``(x * sigmoid(logits))`` in fp32, rounded to ``x``'s dtype, over two CUDA tensors of one shape; the gradient
    reaches both in their dtypes."""
    return _SigmoidGate.apply(x, logits)


def warm_sigmoid_gate_kernels(device: torch.device, dtype: torch.dtype, logit_dtype: torch.dtype) -> None:
    """Compile both kernels for ``dtype`` inputs and ``logit_dtype`` logits. Rank-local."""
    # A layer's width, and so its element count, is a multiple of 16.
    x = torch.zeros(16, device=device, dtype=dtype, requires_grad=True)
    logits = torch.zeros(16, device=device, dtype=logit_dtype, requires_grad=True)
    out = sigmoid_gate(x, logits)
    torch.autograd.grad(out, (x, logits), torch.ones_like(out))

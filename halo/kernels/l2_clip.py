"""Triton kernels for Inkling 2's L2 clips: each head vector, optionally times a learned per-head scale, scaled down to a
threshold when its norm exceeds it, then optionally rounded and scaled by its token's position log-scale, one launch per
direction. The row count, the head count and the sequence length are runtime arguments, so a layout compiles once."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra import libdevice

_BLOCK_ROWS = 16
_NUM_WARPS = 4
_RUNTIME_ARGS = ["rows", "heads", "seq_len", "position_stride"]


@triton.jit
def _clip_terms(x_ptr, scale_ptr, rows, heads, width, threshold, SCALED: tl.constexpr, BLOCK_ROWS: tl.constexpr,
                BLOCK_D: tl.constexpr):  # fmt: skip
    """The program's rows, the fp32 scaled vectors, their norms, ``1 / (norm + 1e-6)`` and the clip factor."""
    row = tl.program_id(0).to(tl.int64) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    cols = tl.arange(0, BLOCK_D)
    in_cell = (row < rows)[:, None] & (cols < width)[None, :]
    x = tl.load(x_ptr + row[:, None] * width + cols[None, :], mask=in_cell, other=0.0).to(tl.float32)
    if SCALED:
        x = x * tl.load(scale_ptr + (row % heads)[:, None] * width + cols[None, :], mask=in_cell, other=0.0).to(
            tl.float32
        )
    norm = tl.sqrt_rn(tl.sum(x * x, axis=1))
    # ``threshold / (norm + eps)`` is ``Tensor.__rdiv__``: a reciprocal, then the multiply.
    reciprocal = tl.math.div_rn(tl.full([], 1.0, tl.float32), norm + 1e-6)
    clip = reciprocal * threshold
    return row, cols, in_cell, x, norm, reciprocal, clip, tl.minimum(clip, 1.0)


@triton.jit
def _log_scale(position_ptr, row, rows, heads, seq_len, position_stride, alpha, floor):
    """``1 + alpha * log(max((position + 1) / floor, 1))`` of each row's token."""
    token = row // heads
    position = tl.load(position_ptr + (token // seq_len) * position_stride + token % seq_len, mask=row < rows, other=0)
    ratio = (position + 1).to(tl.float32) * tl.math.div_rn(tl.full([], 1.0, tl.float32), floor)
    return 1.0 + alpha * libdevice.log(tl.maximum(ratio, 1.0))


@triton.jit(do_not_specialize=_RUNTIME_ARGS)
def _forward_kernel(
    x_ptr, scale_ptr, position_ptr, out_ptr, rows, heads, seq_len, position_stride, width, threshold, alpha, floor,
    SCALED: tl.constexpr, LOG_SCALED: tl.constexpr, BLOCK_ROWS: tl.constexpr, BLOCK_D: tl.constexpr,
):  # fmt: skip
    row, cols, in_cell, x, _, _, _, factor = _clip_terms(
        x_ptr, scale_ptr, rows, heads, width, threshold, SCALED, BLOCK_ROWS, BLOCK_D
    )
    out = x * factor[:, None]
    if LOG_SCALED:
        scale = _log_scale(position_ptr, row, rows, heads, seq_len, position_stride, alpha, floor)
        out = out.to(out_ptr.dtype.element_ty).to(tl.float32) * scale[:, None]
    tl.store(out_ptr + row[:, None] * width + cols[None, :], out.to(out_ptr.dtype.element_ty), mask=in_cell)


@triton.jit(do_not_specialize=_RUNTIME_ARGS)
def _backward_kernel(
    x_ptr, scale_ptr, position_ptr, grad_ptr, dx_ptr, rows, heads, seq_len, position_stride, width, threshold, alpha,
    floor, SCALED: tl.constexpr, LOG_SCALED: tl.constexpr, BLOCK_ROWS: tl.constexpr, BLOCK_D: tl.constexpr,
):  # fmt: skip
    # Through y = x * f with f = min(t / (n + eps), 1) and n = |x|: dx = g f + x / n * (-(t * g.x) / (n + eps)^2),
    # the second term only where the clip is active, in the reference's order of operations.
    row, cols, in_cell, x, norm, reciprocal, clip, factor = _clip_terms(
        x_ptr, scale_ptr, rows, heads, width, threshold, SCALED, BLOCK_ROWS, BLOCK_D
    )
    grad = tl.load(grad_ptr + row[:, None] * width + cols[None, :], mask=in_cell, other=0.0).to(tl.float32)
    if LOG_SCALED:
        scale = _log_scale(position_ptr, row, rows, heads, seq_len, position_stride, alpha, floor)
        grad = (grad * scale[:, None]).to(dx_ptr.dtype.element_ty).to(tl.float32)
    grad_clip = tl.where(clip <= 1.0, tl.sum(grad * x, axis=1), 0.0)
    grad_norm = -(grad_clip * threshold) * (reciprocal * reciprocal)
    direction = tl.where(norm[:, None] == 0.0, 0.0, tl.math.div_rn(x, norm[:, None]))
    dx = grad * factor[:, None] + grad_norm[:, None] * direction
    if SCALED:
        dx = dx * tl.load(scale_ptr + (row % heads)[:, None] * width + cols[None, :], mask=in_cell, other=0.0).to(
            tl.float32
        )
    tl.store(dx_ptr + row[:, None] * width + cols[None, :], dx.to(dx_ptr.dtype.element_ty), mask=in_cell)


class _L2Clip(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, threshold, scale, positions, alpha, floor):
        if ctx.needs_input_grad[2]:
            raise ValueError("l2_clip takes a frozen scale; a trained scale runs the reference forward")
        x = x.contiguous()
        seq_len, heads, width = x.shape[-3:]
        empty = x.new_empty(0)
        position_stride = positions.stride(0) if positions is not None and positions.shape[0] > 1 else 0
        args = (
            scale if scale is not None else empty,
            positions if positions is not None else empty.long(),
        )
        sizes = (x.numel() // width, heads, seq_len, position_stride, width, threshold, alpha, floor)
        options = {
            "SCALED": scale is not None,
            "LOG_SCALED": positions is not None,
            "BLOCK_ROWS": _BLOCK_ROWS,
            "BLOCK_D": triton.next_power_of_2(width),
            "num_warps": _NUM_WARPS,
            "enable_fp_fusion": False,
        }
        out = torch.empty_like(x)
        _forward_kernel[(triton.cdiv(sizes[0], _BLOCK_ROWS),)](x, *args, out, *sizes, **options)
        ctx.save_for_backward(x, *args)
        ctx.sizes, ctx.options = sizes, options
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        x, *args = ctx.saved_tensors
        dx = torch.empty_like(x)
        grid = (triton.cdiv(ctx.sizes[0], _BLOCK_ROWS),)
        _backward_kernel[grid](x, *args, grad_out.contiguous(), dx, *ctx.sizes, **ctx.options)
        return dx, None, None, None, None, None


def l2_clip(
    x: torch.Tensor,
    threshold: float,
    scale: torch.Tensor | None = None,
    positions: torch.Tensor | None = None,
    alpha: float = 0.0,
    floor: float = 1.0,
) -> torch.Tensor:
    """``[..., T, H, D]`` ``x`` (times the frozen ``[H, D]`` ``scale``) times ``min(threshold / (|v| + 1e-6), 1)`` per
    head vector ``v``, in fp32 and rounded to ``x``'s dtype; with ``positions`` (``[B or 1, T]``) then times
    ``1 + alpha * log(max((position + 1) / floor, 1))`` and rounded again. CUDA tensors; the gradient reaches ``x``."""
    return _L2Clip.apply(x, threshold, scale, positions, alpha, floor)


def warm_l2_clip_kernels(
    device: torch.device, dtype: torch.dtype, heads: int, width: int, scale: torch.Tensor | None, log_scaled: bool
) -> None:
    """Compile both kernels for ``dtype`` inputs of ``width`` per head, with the frozen ``scale`` or none. Rank-local."""
    x = torch.zeros(1, 1, heads, width, device=device, dtype=dtype, requires_grad=True)
    positions = torch.zeros(1, 1, device=device, dtype=torch.long) if log_scaled else None
    out = l2_clip(x, 1.0, scale, positions, 0.1, 8.0)
    torch.autograd.grad(out, x, torch.ones_like(out))

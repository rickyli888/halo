"""Triton kernels for Inkling 2's short convolutions: a depthwise causal convolution over the sequence, its residual
and its output scale, one launch per direction, on static per-channel taps or on static taps plus per-token taps shared
within a channel group. With ``positions`` a tap stops at its token's document start. Lengths, tap strides and flags
are runtime arguments, so a dtype layout and channel count compile once."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

_BLOCK_T = 32
# Channels per program on static taps; on dynamic taps a program covers one channel group.
_BLOCK_C = 128
_NUM_WARPS = 4
# Specialized, a length off a multiple of 16, a stride of 1 or a flag at 1 would compile another binary mid-run. The
# channel and group widths stay specialized: their multiple of 16 is what lets a load read 16 bytes at a time.
_RUNTIME_ARGS = [
    "seq_len", "tap_offset", "tap_channel_stride", "tap_lag_stride", "position_stride", "has_mask", "has_positions",
]  # fmt: skip


@triton.jit
def _tile(program_c, channels, group_width, BLOCK_T: tl.constexpr, BLOCK_C: tl.constexpr):
    tokens = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    lanes = tl.arange(0, BLOCK_C)
    cols = program_c * group_width + lanes
    return tokens, cols, (lanes < group_width) & (cols < channels)


@triton.jit
def _tap_valid(position_ptr, row, position_stride, tokens, lag, seq_len, has_positions):
    """Whether the tap of ``tokens`` at ``lag`` reads a token of the row and, with positions, of its document."""
    valid = (tokens >= lag) & (tokens < seq_len)
    if has_positions:
        positions = tl.load(position_ptr + row * position_stride + tokens, mask=valid, other=0)
        valid = valid & (positions >= lag)
    return valid


@triton.jit
def _input(x_ptr, mask_ptr, row, seq_len, channels, tokens, cols, in_col, valid, has_mask):
    """``[T, C]`` fp32 inputs at ``tokens``, zero where not ``valid``, times the padding mask."""
    cells = (row * seq_len + tokens)[:, None] * channels + cols[None, :]
    x = tl.load(x_ptr + cells, mask=valid[:, None] & in_col[None, :], other=0.0).to(tl.float32)
    if has_mask:
        x = x * tl.load(mask_ptr + row * seq_len + tokens, mask=valid, other=0.0)[:, None]
    return x


@triton.jit
def _static_tap(tap_ptr, cols, lag, in_col, tap_offset, tap_channel_stride, tap_lag_stride):
    cells = tap_offset + cols * tap_channel_stride + lag * tap_lag_stride
    return tl.load(tap_ptr + cells, mask=in_col, other=0.0).to(tl.float32)[None, :]


@triton.jit
def _dynamic_tap(dynamic_ptr, row, seq_len, groups, group, tokens, lag, valid, KERNEL: tl.constexpr):
    cells = ((row * seq_len + tokens) * groups + group) * KERNEL + lag
    return tl.load(dynamic_ptr + cells, mask=valid, other=0.0).to(tl.float32)[:, None]


@triton.jit(do_not_specialize=_RUNTIME_ARGS)
def _forward_kernel(
    x_ptr, tap_ptr, dynamic_ptr, mask_ptr, position_ptr, out_ptr,
    seq_len, channels, group_width, tap_offset, tap_channel_stride, tap_lag_stride, position_stride,
    has_mask, has_positions, divisor,
    KERNEL: tl.constexpr, DYNAMIC: tl.constexpr, BLOCK_T: tl.constexpr, BLOCK_C: tl.constexpr,
):  # fmt: skip
    row, group = tl.program_id(2).to(tl.int64), tl.program_id(1)
    tokens, cols, in_col = _tile(group, channels, group_width, BLOCK_T, BLOCK_C)
    in_token = tokens < seq_len
    acc = tl.zeros((BLOCK_T, BLOCK_C), dtype=tl.float32)
    if DYNAMIC:
        # Rounded products summed from lag 0, as the reference's ``(windows * weights).sum(-1)``.
        for lag in tl.static_range(KERNEL):
            valid = _tap_valid(position_ptr, row, position_stride, tokens, lag, seq_len, has_positions)
            x = _input(x_ptr, mask_ptr, row, seq_len, channels, tokens - lag, cols, in_col, valid, has_mask)
            tap = _static_tap(tap_ptr, cols, lag, in_col, tap_offset, tap_channel_stride, tap_lag_stride)
            tap = tap + _dynamic_tap(dynamic_ptr, row, seq_len, channels // group_width, group, tokens, lag, in_token,
                                     KERNEL)  # fmt: skip
            acc += x * tap
    else:
        # Fused multiply-adds from the oldest tap, as causal-conv1d accumulates.
        for step in tl.static_range(KERNEL):
            lag = KERNEL - 1 - step
            valid = _tap_valid(position_ptr, row, position_stride, tokens, lag, seq_len, has_positions)
            x = _input(x_ptr, mask_ptr, row, seq_len, channels, tokens - lag, cols, in_col, valid, has_mask)
            acc = tl.fma(
                x, _static_tap(tap_ptr, cols, lag, in_col, tap_offset, tap_channel_stride, tap_lag_stride), acc
            )
    cells = (row * seq_len + tokens)[:, None] * channels + cols[None, :]
    in_cell = in_token[:, None] & in_col[None, :]
    residual = tl.load(x_ptr + cells, mask=in_cell, other=0.0).to(tl.float32)
    # ``/ divisor`` multiplies by its fp32 reciprocal, as torch divides by a Python scalar.
    out = (acc + residual) * tl.math.div_rn(tl.full([], 1.0, tl.float32), divisor)
    tl.store(out_ptr + cells, out.to(out_ptr.dtype.element_ty), mask=in_cell)


@triton.jit(do_not_specialize=_RUNTIME_ARGS)
def _backward_kernel(
    x_ptr, tap_ptr, dynamic_ptr, mask_ptr, position_ptr, grad_ptr, dx_ptr, ddynamic_ptr,
    seq_len, channels, group_width, tap_offset, tap_channel_stride, tap_lag_stride, position_stride,
    has_mask, has_positions, divisor,
    KERNEL: tl.constexpr, DYNAMIC: tl.constexpr, BLOCK_T: tl.constexpr, BLOCK_C: tl.constexpr,
):  # fmt: skip
    # With g = grad / divisor: dx[t] = g[t] + mask[t] * sum over lags l of tap_l(t + l) * g[t + l], and a dynamic tap's
    # gradient is its group's sum of g[t] * mask * x[t - l].
    row, group = tl.program_id(2).to(tl.int64), tl.program_id(1)
    groups = channels // group_width
    tokens, cols, in_col = _tile(group, channels, group_width, BLOCK_T, BLOCK_C)
    in_token = tokens < seq_len
    scale = tl.math.div_rn(tl.full([], 1.0, tl.float32), divisor)
    conv = tl.zeros((BLOCK_T, BLOCK_C), dtype=tl.float32)
    for lag in tl.static_range(KERNEL):
        readers = tokens + lag
        valid = _tap_valid(position_ptr, row, position_stride, readers, lag, seq_len, has_positions)
        cells = (row * seq_len + readers)[:, None] * channels + cols[None, :]
        grad = tl.load(grad_ptr + cells, mask=valid[:, None] & in_col[None, :], other=0.0).to(tl.float32) * scale
        tap = _static_tap(tap_ptr, cols, lag, in_col, tap_offset, tap_channel_stride, tap_lag_stride)
        if DYNAMIC:
            conv += grad * (tap + _dynamic_tap(dynamic_ptr, row, seq_len, groups, group, readers, lag, valid, KERNEL))
        else:
            conv = tl.fma(grad, tap, conv)
    if has_mask:
        conv = conv * tl.load(mask_ptr + row * seq_len + tokens, mask=in_token, other=0.0)[:, None]
    cells = (row * seq_len + tokens)[:, None] * channels + cols[None, :]
    in_cell = in_token[:, None] & in_col[None, :]
    grad = tl.load(grad_ptr + cells, mask=in_cell, other=0.0).to(tl.float32) * scale
    tl.store(dx_ptr + cells, (grad + conv).to(dx_ptr.dtype.element_ty), mask=in_cell)
    if DYNAMIC:
        for lag in tl.static_range(KERNEL):
            valid = _tap_valid(position_ptr, row, position_stride, tokens, lag, seq_len, has_positions)
            x = _input(x_ptr, mask_ptr, row, seq_len, channels, tokens - lag, cols, in_col, valid, has_mask)
            target = ddynamic_ptr + ((row * seq_len + tokens) * groups + group) * KERNEL + lag
            tl.store(target, tl.sum(grad * x, axis=1).to(ddynamic_ptr.dtype.element_ty), mask=in_token)


def _launch(x: torch.Tensor, taps: torch.Tensor, dynamic: torch.Tensor | None) -> tuple[tuple, tuple, dict]:
    """Grid, the size and tap-layout arguments, and the options. Static taps are ``nn.Conv1d``'s ``[C, K]`` (the last
    weights the current token), dynamic ones' static part ``[K, C]`` by lag; both are read in place."""
    rows, seq_len, channels = x.shape
    if dynamic is None:
        kernel, group_width, block_c = taps.shape[1], _BLOCK_C, _BLOCK_C
        layout = ((kernel - 1) * taps.stride(1), taps.stride(0), -taps.stride(1))
    else:
        kernel, group_width = taps.shape[0], channels // dynamic.shape[2]
        block_c = triton.next_power_of_2(group_width)
        layout = (0, taps.stride(1), taps.stride(0))
    grid = (triton.cdiv(seq_len, _BLOCK_T), triton.cdiv(channels, group_width), rows)
    options = {
        "KERNEL": kernel,
        "DYNAMIC": dynamic is not None,
        "BLOCK_T": _BLOCK_T,
        "BLOCK_C": block_c,
        "num_warps": _NUM_WARPS,
        # Each product and sum rounds as the reference's separate kernels do; the static taps fuse explicitly.
        "enable_fp_fusion": False,
    }
    return grid, (seq_len, channels, group_width, *layout), options


class _ShortConvolution(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, taps, dynamic, mask, positions, divisor):
        if ctx.needs_input_grad[1]:
            raise ValueError("short_convolution takes frozen static taps; a trained tap runs the reference forward")
        x = x.contiguous()
        empty = x.new_empty(0)
        dynamic = dynamic.contiguous() if dynamic is not None else None
        mask = mask.to(torch.float32).contiguous() if mask is not None else None
        position_stride = positions.stride(0) if positions is not None and positions.shape[0] > 1 else 0
        saved = (
            dynamic if dynamic is not None else empty,
            mask if mask is not None else empty.float(),
            positions.contiguous() if positions is not None else empty.long(),
        )
        flags = (position_stride, int(mask is not None), int(positions is not None), divisor)
        grid, sizes, options = _launch(x, taps, dynamic)
        out = torch.empty_like(x)
        _forward_kernel[grid](x, taps, *saved, out, *sizes, *flags, **options)
        ctx.save_for_backward(x if dynamic is not None else None, taps, *saved)
        ctx.flags, ctx.has_dynamic = flags, dynamic is not None
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        x, taps, dynamic, mask, positions = ctx.saved_tensors
        grad_out = grad_out.contiguous()
        # Static taps' backward never reads the input; any valid pointer of its dtype stands in for it.
        x = x if ctx.has_dynamic else grad_out
        dx = torch.empty_like(x)
        ddynamic = torch.empty_like(dynamic)
        grid, sizes, options = _launch(x, taps, dynamic if ctx.has_dynamic else None)
        _backward_kernel[grid](
            x, taps, dynamic, mask, positions, grad_out, dx, ddynamic, *sizes, *ctx.flags, **options
        )
        return dx, None, ddynamic if ctx.has_dynamic else None, None, None, None


def short_convolution(
    x: torch.Tensor,
    taps: torch.Tensor,
    dynamic: torch.Tensor | None,
    mask: torch.Tensor | None,
    positions: torch.Tensor | None,
    divisor: float,
) -> torch.Tensor:
    """``(sum over lags l of w_l(t) * mask * x[t - l] + x[t]) / divisor`` per channel of ``[B, T, C]`` ``x``, in fp32
    and rounded once to its dtype. Without ``dynamic`` the frozen ``taps`` are ``nn.Conv1d``'s depthwise ``[C, K]``,
    the last weighting the current token; with it they are ``[K, C]`` by lag, and ``dynamic`` (``[B, T, G, K]``) adds
    to every channel of group ``g`` of ``C / G`` at token ``t``. A tap at lag ``l`` reads nothing where ``positions``
    (``[B or 1, T]``) is below ``l``. CUDA tensors; the gradient reaches ``x`` and ``dynamic``."""
    return _ShortConvolution.apply(x, taps, dynamic, mask, positions, divisor)


def warm_short_convolution_kernels(
    dtype: torch.dtype, taps: torch.Tensor, dynamic_dtype: torch.dtype | None, groups: int
) -> None:
    """Compile both kernels for ``taps``, by running them on one short row of ``dtype`` inputs; ``dynamic_dtype=None``
    the static taps. Rank-local."""
    channels = taps.shape[0] if dynamic_dtype is None else taps.shape[1]
    kernel = taps.shape[1] if dynamic_dtype is None else taps.shape[0]
    options = {"device": taps.device, "requires_grad": True}
    x = torch.zeros(1, 2, channels, dtype=dtype, **options)
    dynamic = None
    if dynamic_dtype is not None:
        dynamic = torch.zeros(1, 2, groups, kernel, dtype=dynamic_dtype, **options)
    out = short_convolution(x, taps.detach(), dynamic, None, None, 1.0)
    torch.autograd.grad(out, [t for t in (x, dynamic) if t is not None], torch.ones_like(out))

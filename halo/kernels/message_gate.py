"""Triton kernels for Inkling-2-Mini's message gates around their three projections: the unweighted-RMS-normalized hidden
state and message side by side in the down projection's dtype, and ``(1 - tanh(f)) * hidden + tanh(m) * message`` from
the two gate projections, one launch per direction each. The states may be rows of a wider stack (an ``unbind`` of
the messages); widths and row strides are runtime arguments."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra import libdevice

_BLOCK = 1024
_NUM_WARPS = 8
_RUNTIME_ARGS = ["width", "hidden_stride", "message_stride"]


@triton.jit
def _row_rstd(x_ptr, row, width, stride, eps, BLOCK: tl.constexpr):
    squares = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, width, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        x = tl.load(x_ptr + row * stride + cols, mask=cols < width, other=0.0).to(tl.float32)
        squares += x * x
    return libdevice.rsqrt(tl.sum(squares, axis=0) / width + eps)


@triton.jit
def _normalize_row(x_ptr, out_ptr, row, width, stride, eps, BLOCK: tl.constexpr):
    """``x * rsqrt(mean(x^2) + eps)`` into ``out``'s ``width`` columns of a ``2 * width`` row."""
    rstd = _row_rstd(x_ptr, row, width, stride, eps, BLOCK)
    for start in range(0, width, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        x = tl.load(x_ptr + row * stride + cols, mask=cols < width, other=0.0).to(tl.float32)
        tl.store(out_ptr + row * 2 * width + cols, (x * rstd).to(out_ptr.dtype.element_ty), mask=cols < width)


@triton.jit
def _normalize_row_backward(x_ptr, grad_ptr, dx_ptr, row, width, stride, eps, BLOCK: tl.constexpr):
    """With n = x r and r = rsqrt(mean(x^2) + eps): dx = r dn - x r^3 (dn . x) / width."""
    rstd = _row_rstd(x_ptr, row, width, stride, eps, BLOCK)
    dots = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, width, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        x = tl.load(x_ptr + row * stride + cols, mask=cols < width, other=0.0).to(tl.float32)
        grad = tl.load(grad_ptr + row * 2 * width + cols, mask=cols < width, other=0.0).to(tl.float32)
        dots += grad * x
    coefficient = rstd * rstd * rstd * tl.sum(dots, axis=0) / width
    for start in range(0, width, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        x = tl.load(x_ptr + row * stride + cols, mask=cols < width, other=0.0).to(tl.float32)
        grad = tl.load(grad_ptr + row * 2 * width + cols, mask=cols < width, other=0.0).to(tl.float32)
        dx = grad * rstd - x * coefficient
        tl.store(dx_ptr + row * width + cols, dx.to(dx_ptr.dtype.element_ty), mask=cols < width)


@triton.jit(do_not_specialize=_RUNTIME_ARGS)
def _input_forward_kernel(hidden_ptr, message_ptr, out_ptr, width, hidden_stride, message_stride, eps,
                          BLOCK: tl.constexpr):  # fmt: skip
    row = tl.program_id(0).to(tl.int64)
    _normalize_row(hidden_ptr, out_ptr, row, width, hidden_stride, eps, BLOCK)
    _normalize_row(message_ptr, out_ptr + width, row, width, message_stride, eps, BLOCK)


@triton.jit(do_not_specialize=_RUNTIME_ARGS)
def _input_backward_kernel(hidden_ptr, message_ptr, grad_ptr, dhidden_ptr, dmessage_ptr, width, hidden_stride,
                           message_stride, eps, BLOCK: tl.constexpr):  # fmt: skip
    row = tl.program_id(0).to(tl.int64)
    _normalize_row_backward(hidden_ptr, grad_ptr, dhidden_ptr, row, width, hidden_stride, eps, BLOCK)
    _normalize_row_backward(message_ptr, grad_ptr + width, dmessage_ptr, row, width, message_stride, eps, BLOCK)


@triton.jit
def _mix_terms(hidden_ptr, message_ptr, forget_ptr, gain_ptr, row, cols, width, hidden_stride, message_stride):
    in_col = cols < width
    hidden = tl.load(hidden_ptr + row * hidden_stride + cols, mask=in_col, other=0.0).to(tl.float32)
    message = tl.load(message_ptr + row * message_stride + cols, mask=in_col, other=0.0).to(tl.float32)
    forget = libdevice.tanh(tl.load(forget_ptr + row * width + cols, mask=in_col, other=0.0).to(tl.float32))
    gain = libdevice.tanh(tl.load(gain_ptr + row * width + cols, mask=in_col, other=0.0).to(tl.float32))
    return hidden, message, forget, gain


@triton.jit(do_not_specialize=_RUNTIME_ARGS)
def _mix_forward_kernel(hidden_ptr, message_ptr, forget_ptr, gain_ptr, out_ptr, width, hidden_stride, message_stride,
                        BLOCK: tl.constexpr):  # fmt: skip
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    hidden, message, forget, gain = _mix_terms(
        hidden_ptr, message_ptr, forget_ptr, gain_ptr, row, cols, width, hidden_stride, message_stride
    )
    out = (1.0 - forget) * hidden + gain * message
    tl.store(out_ptr + row * width + cols, out.to(out_ptr.dtype.element_ty), mask=cols < width)


@triton.jit(do_not_specialize=_RUNTIME_ARGS)
def _mix_backward_kernel(
    hidden_ptr, message_ptr, forget_ptr, gain_ptr, grad_ptr, dhidden_ptr, dmessage_ptr, dforget_ptr, dgain_ptr, width,
    hidden_stride, message_stride, BLOCK: tl.constexpr,
):  # fmt: skip
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    in_cell = cols < width
    cells = row * width + cols
    hidden, message, forget, gain = _mix_terms(
        hidden_ptr, message_ptr, forget_ptr, gain_ptr, row, cols, width, hidden_stride, message_stride
    )
    grad = tl.load(grad_ptr + cells, mask=in_cell, other=0.0).to(tl.float32)
    tl.store(dhidden_ptr + cells, (grad * (1.0 - forget)).to(dhidden_ptr.dtype.element_ty), mask=in_cell)
    tl.store(dmessage_ptr + cells, (grad * gain).to(dmessage_ptr.dtype.element_ty), mask=in_cell)
    # torch's tanh backward, ``g * (1 - y * y)``, compiles to a fused multiply-add inside its kernel.
    dforget = -(grad * hidden) * tl.fma(-forget, forget, 1.0)
    tl.store(dforget_ptr + cells, dforget.to(dforget_ptr.dtype.element_ty), mask=in_cell)
    dgain = (grad * message) * tl.fma(-gain, gain, 1.0)
    tl.store(dgain_ptr + cells, dgain.to(dgain_ptr.dtype.element_ty), mask=in_cell)


def _rows(state: torch.Tensor) -> torch.Tensor:
    """``state`` as ``[rows, width]`` rows of unit column stride, a view where its strides allow."""
    rows = state if state.stride(-1) == 1 else state.contiguous()
    return rows.reshape(-1, rows.shape[-1])


class _MessageGateInput(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, message, eps, dtype):
        hidden_rows, message_rows = _rows(hidden), _rows(message)
        rows, width = hidden_rows.shape
        out = torch.empty(*hidden.shape[:-1], 2 * width, device=hidden.device, dtype=dtype)
        _input_forward_kernel[(rows,)](
            hidden_rows, message_rows, out, width, hidden_rows.stride(0), message_rows.stride(0), eps, BLOCK=_BLOCK,
            num_warps=_NUM_WARPS, enable_fp_fusion=False,
        )  # fmt: skip
        ctx.save_for_backward(hidden_rows, message_rows)
        ctx.eps, ctx.shape = eps, hidden.shape
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        hidden_rows, message_rows = ctx.saved_tensors
        rows, width = hidden_rows.shape
        dhidden = torch.empty(ctx.shape, device=grad_out.device, dtype=hidden_rows.dtype)
        dmessage = torch.empty(ctx.shape, device=grad_out.device, dtype=message_rows.dtype)
        _input_backward_kernel[(rows,)](
            hidden_rows, message_rows, grad_out.contiguous(), dhidden, dmessage, width, hidden_rows.stride(0),
            message_rows.stride(0), ctx.eps, BLOCK=_BLOCK, num_warps=_NUM_WARPS, enable_fp_fusion=False,
        )  # fmt: skip
        return dhidden, dmessage, None, None


class _MessageGateMix(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, message, forget, gain):
        hidden_rows, message_rows = _rows(hidden), _rows(message)
        forget, gain = forget.contiguous(), gain.contiguous()
        rows, width = hidden_rows.shape
        out = torch.empty(hidden.shape, device=hidden.device, dtype=torch.float32)
        strides = (width, hidden_rows.stride(0), message_rows.stride(0))
        _mix_forward_kernel[(rows, triton.cdiv(width, _BLOCK))](
            hidden_rows, message_rows, forget, gain, out, *strides, BLOCK=_BLOCK, num_warps=_NUM_WARPS,
            enable_fp_fusion=False,
        )  # fmt: skip
        ctx.save_for_backward(hidden_rows, message_rows, forget, gain)
        ctx.shape, ctx.strides = hidden.shape, strides
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        hidden_rows, message_rows, forget, gain = ctx.saved_tensors
        rows, width = hidden_rows.shape
        grads = (
            torch.empty(ctx.shape, device=grad_out.device, dtype=hidden_rows.dtype),
            torch.empty(ctx.shape, device=grad_out.device, dtype=message_rows.dtype),
            torch.empty_like(forget),
            torch.empty_like(gain),
        )
        _mix_backward_kernel[(rows, triton.cdiv(width, _BLOCK))](
            hidden_rows, message_rows, forget, gain, grad_out.contiguous(), *grads, *ctx.strides, BLOCK=_BLOCK,
            num_warps=_NUM_WARPS, enable_fp_fusion=False,
        )  # fmt: skip
        return grads


def message_gate_input(hidden: torch.Tensor, message: torch.Tensor, eps: float, dtype: torch.dtype) -> torch.Tensor:
    """``cat([n(hidden), n(message)], -1)`` with ``n(x) = x * rsqrt(mean(x^2) + eps)`` in fp32, rounded once to
    ``dtype``. CUDA tensors of one shape; the gradient reaches both in their dtypes."""
    return _MessageGateInput.apply(hidden, message, eps, dtype)


def message_gate_mix(
    hidden: torch.Tensor, message: torch.Tensor, forget: torch.Tensor, gain: torch.Tensor
) -> torch.Tensor:
    """``(1 - tanh(forget)) * hidden + tanh(gain) * message`` in fp32 over four CUDA tensors of one shape; the gradient
    reaches each in its dtype."""
    return _MessageGateMix.apply(hidden, message, forget, gain)


def warm_message_gate_kernels(
    device: torch.device,
    width: int,
    state_dtype: torch.dtype,
    input_dtype: torch.dtype,
    gate_dtypes: tuple[torch.dtype, torch.dtype],
) -> None:
    """Compile the four kernels for one layout: states in ``state_dtype``, the down projection's input in
    ``input_dtype`` and the two gate projections' outputs in ``gate_dtypes``. Rank-local."""
    options = {"device": device, "requires_grad": True}
    hidden, message = (torch.zeros(1, width, dtype=state_dtype, **options) for _ in range(2))
    forget, gain = (torch.zeros(1, width, dtype=dtype, **options) for dtype in gate_dtypes)
    inputs = message_gate_input(hidden, message, 1e-6, input_dtype)
    mixed = message_gate_mix(hidden, message, forget, gain)
    torch.autograd.grad((inputs.float().sum(), mixed.sum()), (hidden, message, forget, gain))

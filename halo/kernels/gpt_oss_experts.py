from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.kernels.fused_glu import GluCombine, _clamped_glu_terms, _glu_launch
from halo.kernels.moe_permute import _BLOCK_H


@triton.jit
def _load_biased(ptr, bias_ptr, mask, DTYPE: tl.constexpr):
    total = tl.load(ptr, mask=mask, other=0.0).to(tl.float32) + tl.load(bias_ptr, mask=mask, other=0.0).to(tl.float32)
    return total.to(DTYPE).to(tl.float32)


@triton.jit(do_not_specialize=["n_rows"])
def _biased_glu_fwd_kernel(
    gate_up_ptr,
    bias_ptr,
    expert_ids_ptr,
    out_ptr,
    n_rows,
    width,
    alpha,
    limit,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = col_mask & (row < n_rows)
        expert = tl.load(expert_ids_ptr + row, mask=row < n_rows, other=0).to(tl.int64)
        gate_ptr, gate_bias_ptr = gate_up_ptr + row * 2 * width + cols, bias_ptr + expert * 2 * width + cols
        gate = _load_biased(gate_ptr, gate_bias_ptr, mask, gate_up_ptr.dtype.element_ty)
        up = _load_biased(gate_ptr + width, gate_bias_ptr + width, mask, gate_up_ptr.dtype.element_ty)
        activated, up_g, _, _, _ = _clamped_glu_terms(gate, up, alpha, limit, False, True)
        tl.store(out_ptr + row * width + cols, activated * up_g, mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _biased_glu_bwd_kernel(
    gate_up_ptr,
    bias_ptr,
    expert_ids_ptr,
    dout_ptr,
    dgate_up_ptr,
    n_rows,
    width,
    alpha,
    limit,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = col_mask & (row < n_rows)
        expert = tl.load(expert_ids_ptr + row, mask=row < n_rows, other=0).to(tl.int64)
        gate_offset = row * 2 * width + cols
        gate_bias_ptr = bias_ptr + expert * 2 * width + cols
        gate = _load_biased(gate_up_ptr + gate_offset, gate_bias_ptr, mask, gate_up_ptr.dtype.element_ty)
        up = _load_biased(gate_up_ptr + gate_offset + width, gate_bias_ptr + width, mask, gate_up_ptr.dtype.element_ty)
        dout = tl.load(dout_ptr + row * width + cols, mask=mask).to(tl.float32)
        activated, up_g, gate_a, s, _ = _clamped_glu_terms(gate, up, alpha, limit, False, True)
        dglu = s + gate_a * alpha * s * (1.0 - s)
        dgate = dout * up_g * dglu * tl.where(gate <= limit, 1.0, 0.0)
        dup = dout * activated * tl.where((up >= -limit) & (up <= limit), 1.0, 0.0)
        tl.store(dgate_up_ptr + gate_offset, dgate, mask=mask)
        tl.store(dgate_up_ptr + gate_offset + width, dup, mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _biased_unpermute_fwd_kernel(
    expert_out_ptr,
    bias_ptr,
    expert_ids_ptr,
    weight_ptr,
    inv_map_ptr,
    out_ptr,
    n_rows,
    hidden,
    TOP_K: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    col_mask = cols < hidden
    total = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        row = tl.load(inv_map_ptr + token * TOP_K + k)
        valid = row < n_rows
        expert = tl.load(expert_ids_ptr + row, mask=valid, other=0).to(tl.int64)
        weight = tl.load(weight_ptr + row, mask=valid, other=0.0).to(tl.float32)
        expert_out = _load_biased(
            expert_out_ptr + row * hidden + cols,
            bias_ptr + expert * hidden + cols,
            col_mask & valid,
            expert_out_ptr.dtype.element_ty,
        )
        total += expert_out * weight
    tl.store(out_ptr + token * hidden + cols, total, mask=col_mask)


@triton.jit(do_not_specialize=["grad_out_stride", "weight_grad"])
def _biased_unpermute_bwd_kernel(
    grad_out_ptr,
    expert_out_ptr,
    bias_ptr,
    expert_ids_ptr,
    weight_ptr,
    token_idx_ptr,
    grad_expert_ptr,
    grad_weight_ptr,
    hidden,
    grad_out_stride,
    weight_grad,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    token = tl.load(token_idx_ptr + row).to(tl.int64)
    expert = tl.load(expert_ids_ptr + row).to(tl.int64)
    weight = tl.load(weight_ptr + row).to(tl.float32)
    dot = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for start in range(0, hidden, BLOCK_H):
        cols = start + tl.arange(0, BLOCK_H)
        mask = cols < hidden
        grad = tl.load(grad_out_ptr + token * grad_out_stride + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(grad_expert_ptr + row * hidden + cols, grad * weight, mask=mask)
        if weight_grad:
            expert_out = _load_biased(
                expert_out_ptr + row * hidden + cols,
                bias_ptr + expert * hidden + cols,
                mask,
                expert_out_ptr.dtype.element_ty,
            )
            dot += grad * expert_out
    if weight_grad:
        tl.store(grad_weight_ptr + row, tl.sum(dot, axis=0))


class BiasedPackedGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate_up: torch.Tensor, bias: torch.Tensor, expert_ids: torch.Tensor, combine: GluCombine):
        n_rows, width = gate_up.shape[0], gate_up.shape[1] // 2
        ctx.save_for_backward(gate_up, bias, expert_ids)
        ctx.combine = combine
        out = gate_up.new_empty(n_rows, width)
        grid, tile = _glu_launch(n_rows, width)
        _biased_glu_fwd_kernel[grid](
            gate_up, bias, expert_ids, out, n_rows, width, combine.alpha, combine.limit, **tile
        )
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        gate_up, bias, expert_ids = ctx.saved_tensors
        n_rows, width = gate_up.shape[0], gate_up.shape[1] // 2
        grad = torch.empty_like(gate_up)
        grid, tile = _glu_launch(n_rows, width)
        _biased_glu_bwd_kernel[grid](
            gate_up,
            bias,
            expert_ids,
            grad_out.contiguous(),
            grad,
            n_rows,
            width,
            ctx.combine.alpha,
            ctx.combine.limit,
            **tile,
        )
        return grad, None, None, None


class BiasedWeightedUnpermute(torch.autograd.Function):
    @staticmethod
    def forward(ctx, expert_out, weights, bias, expert_ids, sorted_token_idx, inv_map):
        ctx.weight_grad = ctx.needs_input_grad[1]
        ctx.save_for_backward(expert_out if ctx.weight_grad else None, weights, bias, expert_ids, sorted_token_idx)
        n_tokens, top_k = inv_map.shape
        n_rows, hidden = expert_out.shape
        out = expert_out.new_empty(n_tokens, hidden)
        _biased_unpermute_fwd_kernel[(n_tokens, triton.cdiv(hidden, _BLOCK_H))](
            expert_out,
            bias,
            expert_ids,
            weights,
            inv_map,
            out,
            n_rows,
            hidden,
            TOP_K=top_k,
            BLOCK_H=_BLOCK_H,
        )
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        expert_out, weights, bias, expert_ids, sorted_token_idx = ctx.saved_tensors
        if grad_out.stride(-1) != 1:
            grad_out = grad_out.contiguous()
        n_rows, hidden = sorted_token_idx.shape[0], grad_out.shape[-1]
        grad_expert = grad_out.new_empty(n_rows, hidden)
        grad_weights = grad_out.new_empty(n_rows if ctx.weight_grad else 0, dtype=torch.float32)
        _biased_unpermute_bwd_kernel[(n_rows,)](
            grad_out,
            expert_out if ctx.weight_grad else grad_expert,
            bias,
            expert_ids,
            weights,
            sorted_token_idx,
            grad_expert,
            grad_weights,
            hidden,
            grad_out.stride(0),
            int(ctx.weight_grad),
            BLOCK_H=_BLOCK_H,
        )
        return grad_expert, grad_weights.to(weights.dtype) if ctx.weight_grad else None, None, None, None, None

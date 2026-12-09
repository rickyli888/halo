"""Triton kernels for Inkling 2's attention residuals: learned queries attend, per position, over the unweighted-RMS-
normalized finished blocks and the partial one, one launch per direction. A position is one program's work with no
atomic, so a run repeats; the hidden size and the state count are runtime arguments, so a dtype layout compiles once
per padded state width."""

from __future__ import annotations

import itertools

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

# The finished blocks plus the partial one a call reads at most: Inkling-2-Small's final residual reads nine. A call
# pads its states to 8 or to 16, the two widths the warm-up compiles.
MAX_STATES = 16
_STATE_WIDTHS = (8, MAX_STATES)
# Columns per step of the hidden loop, and the warps that share them in each direction.
_BLOCK = 256
_FORWARD_WARPS = 8
_BACKWARD_WARPS = 4


@triton.jit
def _state_tile(block_ptr, partial_ptr, row, blocks, hidden, cols, lanes):
    """The row's ``[S_PAD, BLOCK]`` fp32 states at ``cols``: the finished blocks, then the partial one, then zeros."""
    in_col = cols < hidden
    block = tl.load(
        block_ptr + (row * blocks + lanes[:, None]) * hidden + cols[None, :],
        mask=(lanes[:, None] < blocks) & in_col[None, :],
        other=0.0,
    ).to(tl.float32)
    partial = tl.load(partial_ptr + row * hidden + cols, mask=in_col, other=0.0).to(tl.float32)
    return tl.where(lanes[:, None] == blocks, partial[None, :], block)


@triton.jit
def _query_tile(query_ptr, queries, hidden, cols, heads):
    return tl.load(
        query_ptr + heads[:, None] * hidden + cols[None, :],
        mask=(heads[:, None] < queries) & (cols[None, :] < hidden),
        other=0.0,
    ).to(tl.float32)


@triton.jit
def _softmax_weights(dots, rstd, in_weight, scale):
    """Each query's softmax over the states of ``scale * rstd * dots``, zero off ``in_weight``."""
    logits = tl.where(in_weight, dots * rstd[:, None] * scale, float("-inf"))
    weights = tl.exp(logits - tl.max(logits, axis=0)[None, :])
    return tl.where(in_weight, weights / tl.sum(weights, axis=0)[None, :], 0.0)


@triton.jit(do_not_specialize=["states", "queries"])
def _forward_kernel(
    block_ptr, partial_ptr, query_ptr, out_ptr, rstd_ptr, dot_ptr, states, queries, hidden, eps, scale,
    S_PAD: tl.constexpr, Q_PAD: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    row = tl.program_id(0).to(tl.int64)
    lanes = tl.arange(0, S_PAD)
    heads = tl.arange(0, Q_PAD)
    blocks = states - 1
    # Products accumulate per column and reduce once, after the loop.
    squares = tl.zeros((S_PAD, BLOCK), dtype=tl.float32)
    dots = tl.zeros((S_PAD, Q_PAD, BLOCK), dtype=tl.float32)
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        x = _state_tile(block_ptr, partial_ptr, row, blocks, hidden, cols, lanes)
        query = _query_tile(query_ptr, queries, hidden, cols, heads)
        squares += x * x
        dots += x[:, None, :] * query[None, :, :]
    rstd = tl.rsqrt(tl.sum(squares, axis=1) / hidden + eps)
    dots = tl.sum(dots, axis=2)
    in_state = lanes < states
    in_weight = in_state[:, None] & (heads[None, :] < queries)
    weights = _softmax_weights(dots, rstd, in_weight, scale)
    tl.store(rstd_ptr + row * states + lanes, rstd, mask=in_state)
    tl.store(dot_ptr + (row * states + lanes[:, None]) * queries + heads[None, :], dots, mask=in_weight)
    mixing = weights * rstd[:, None]
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        x = _state_tile(block_ptr, partial_ptr, row, blocks, hidden, cols, lanes)
        out = tl.sum(mixing[:, :, None] * x[:, None, :], axis=0)
        in_out = (heads[:, None] < queries) & (cols[None, :] < hidden)
        tl.store(out_ptr + (row * queries + heads[:, None]) * hidden + cols[None, :], out, mask=in_out)


@triton.jit(do_not_specialize=["states", "queries"])
def _backward_kernel(
    block_ptr, partial_ptr, query_ptr, grad_ptr, rstd_ptr, dot_ptr, dblock_ptr, dpartial_ptr, dlogit_ptr,
    states, queries, hidden, scale, S_PAD: tl.constexpr, Q_PAD: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    # With n_j = r_j x_j, l_qj = scale (n_j . q_q), w = softmax_j(l) and out_q = sum_j w_qj n_j: the gradient reaching
    # n_j is u_j = sum_q (w_qj g_q + scale dl_qj q_q), and dx_j = r_j u_j - x_j r_j^3 (u_j . x_j) / hidden. Tiles stay
    # [S_PAD, BLOCK], one query at a time: [S_PAD, Q_PAD, BLOCK] products and accumulators multiply the registers.
    row = tl.program_id(0).to(tl.int64)
    lanes = tl.arange(0, S_PAD)
    heads = tl.arange(0, Q_PAD)
    blocks = states - 1
    in_state = lanes < states
    in_weight = in_state[:, None] & (heads[None, :] < queries)
    weight_cells = (row * states + lanes[:, None]) * queries + heads[None, :]
    rstd = tl.load(rstd_ptr + row * states + lanes, mask=in_state, other=0.0)
    query_dots = tl.load(dot_ptr + weight_cells, mask=in_weight, other=0.0)
    weights = _softmax_weights(query_dots, rstd, in_weight, scale)
    grad_row = grad_ptr + row * queries * hidden
    grad_dots = tl.zeros((S_PAD, Q_PAD), dtype=tl.float32)
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        x = _state_tile(block_ptr, partial_ptr, row, blocks, hidden, cols, lanes)
        for head in tl.static_range(Q_PAD):
            grad = tl.load(grad_row + head * hidden + cols, mask=(cols < hidden) & (head < queries), other=0.0)
            grad_dots += tl.where(heads[None, :] == head, tl.sum(x * grad[None, :], axis=1)[:, None], 0.0)
    dweights = grad_dots * rstd[:, None]
    dlogits = weights * (dweights - tl.sum(weights * dweights, axis=0)[None, :])
    tl.store(dlogit_ptr + weight_cells, dlogits * rstd[:, None], mask=in_weight)
    query_grads = dlogits * scale
    coefficient = rstd * rstd * rstd * tl.sum(weights * grad_dots + query_grads * query_dots, axis=1) / hidden
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < hidden
        x = _state_tile(block_ptr, partial_ptr, row, blocks, hidden, cols, lanes)
        normed_grad = tl.zeros((S_PAD, BLOCK), dtype=tl.float32)
        for head in tl.static_range(Q_PAD):
            in_head = in_col & (head < queries)
            grad = tl.load(grad_row + head * hidden + cols, mask=in_head, other=0.0)
            query = tl.load(query_ptr + head * hidden + cols, mask=in_head, other=0.0)
            weight = tl.sum(tl.where(heads[None, :] == head, weights, 0.0), axis=1)
            query_grad = tl.sum(tl.where(heads[None, :] == head, query_grads, 0.0), axis=1)
            normed_grad += weight[:, None] * grad[None, :] + query_grad[:, None] * query[None, :]
        dx = normed_grad * rstd[:, None] - x * coefficient[:, None]
        tl.store(
            dblock_ptr + (row * blocks + lanes[:, None]) * hidden + cols[None, :],
            dx.to(dblock_ptr.dtype.element_ty),
            mask=(lanes[:, None] < blocks) & in_col[None, :],
        )
        tl.store(
            dpartial_ptr + row * hidden + cols[None, :] + 0 * lanes[:, None],
            dx.to(dpartial_ptr.dtype.element_ty),
            mask=(lanes[:, None] == blocks) & in_col[None, :],
        )


def _launch_options(states: int, queries: int, warps: int) -> dict:
    width = next(width for width in _STATE_WIDTHS if states <= width)
    return {"S_PAD": width, "Q_PAD": triton.next_power_of_2(queries), "BLOCK": _BLOCK, "num_warps": warps}


class _AttentionResidual(torch.autograd.Function):
    @staticmethod
    def forward(ctx, block_states: torch.Tensor, partial: torch.Tensor, queries: torch.Tensor, eps: float):
        hidden, blocks, count = partial.shape[-1], block_states.shape[-2], queries.shape[0]
        if blocks + 1 > MAX_STATES:
            raise ValueError(f"{blocks} finished blocks and the partial one exceed MAX_STATES={MAX_STATES}")
        block_states, partial, queries = block_states.contiguous(), partial.contiguous(), queries.contiguous()
        rows = partial.numel() // hidden
        options = {"device": partial.device, "dtype": torch.float32}
        out = torch.empty(rows, count, hidden, **options)
        rstd = torch.empty(rows, blocks + 1, **options)
        dots = torch.empty(rows, blocks + 1, count, **options)
        # An empty block stack is never read; any valid pointer stands in for it.
        _forward_kernel[(rows,)](
            block_states if blocks else partial, partial, queries, out, rstd, dots, blocks + 1, count, hidden, eps,
            hidden**-0.5, **_launch_options(blocks + 1, count, _FORWARD_WARPS),
        )  # fmt: skip
        ctx.save_for_backward(block_states, partial, queries, rstd, dots)
        return out.view(*partial.shape[:-1], count, hidden)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        block_states, partial, queries, rstd, dots = ctx.saved_tensors
        hidden, blocks, count = partial.shape[-1], block_states.shape[-2], queries.shape[0]
        rows = partial.numel() // hidden
        dblock, dpartial = torch.empty_like(block_states), torch.empty_like(partial)
        dlogits = torch.empty_like(dots)
        scale = hidden**-0.5
        _backward_kernel[(rows,)](
            block_states if blocks else partial, partial, queries, grad_out.float().contiguous(), rstd, dots,
            dblock if blocks else dpartial, dpartial, dlogits, blocks + 1, count, hidden, scale,
            **_launch_options(blocks + 1, count, _BACKWARD_WARPS),
        )  # fmt: skip
        dqueries = None
        if ctx.needs_input_grad[2]:
            finished = torch.einsum(
                "rbq,rbh->qh", dlogits[:, :blocks], block_states.float().view(rows, blocks, hidden)
            )
            dqueries = scale * (finished + dlogits[:, blocks].T @ partial.float().view(rows, hidden))
        return dblock, dpartial, dqueries, None


def attention_residual(
    block_states: torch.Tensor, partial: torch.Tensor, queries: torch.Tensor, eps: float
) -> torch.Tensor:
    """``softmax_s(n_s . q * hidden^-0.5)``-weighted sum of ``n_s = x_s * rsqrt(mean(x_s^2) + eps)`` over the states
    ``x_s``, ``[..., blocks, hidden]`` ``block_states`` then ``[..., hidden]`` ``partial``, for each of the ``[queries,
    hidden]`` ``queries``: ``[..., queries, hidden]`` in fp32, every step computed in fp32 as the eager form does. At
    most ``MAX_STATES`` states; CUDA tensors, any float dtypes."""
    return _AttentionResidual.apply(block_states, partial, queries.float(), eps)


def warm_attention_residual_kernels(device: torch.device, block_dtype: torch.dtype, hidden: int, queries: int) -> None:
    """Compile both kernels for one query count, at the hidden size the launches specialize on, for a partial state in
    the blocks' dtype and in fp32 and at both state widths. Rank-local."""
    options = {"device": device, "requires_grad": True}
    for partial_dtype, states in itertools.product(sorted({block_dtype, torch.float32}, key=str), _STATE_WIDTHS):
        block_states = torch.zeros(1, states - 1, hidden, dtype=block_dtype, **options)
        partial = torch.zeros(1, hidden, dtype=partial_dtype, **options)
        query = torch.zeros(queries, hidden, **options)
        out = attention_residual(block_states, partial, query, 1e-6)
        torch.autograd.grad(out, (block_states, partial, query), torch.ones_like(out))

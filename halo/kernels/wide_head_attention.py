"""Exact causal attention for heads wider than FlashAttention takes (Gemma 4's 512), causal within each packed
document, in memory linear in the row. The forward is a Triton flash kernel holding the query tile and half the output
width per program, which fits shared and tensor memory at this width; it saves the output and the logsumexp. The
backward recomputes the scores one query chunk at a time on tensor-core GEMMs, with one fused pass from scores to
probabilities and their gradients."""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.kernels.fp32_matmul import bmm_fp32

SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)
# Lengths and positions change per batch; specialized, each divisibility class of one would compile a binary mid-run.
_FORWARD_RUNTIME_ARGUMENTS = ["seq"]
_SCORE_RUNTIME_ARGUMENTS = ["chunk", "first_position", "first_key", "keys"]
_NO_SCORE = tl.constexpr(-1.0e30)
# The backward's per-chunk fp32 scores and score gradients and their 16-bit probabilities and gradients.
_BACKWARD_BYTES_PER_SCORE = 12
BACKWARD_SCORE_BUDGET_BYTES = 2 * 2**30
# Query chunks are whole multiples of this, so their GEMMs keep aligned shapes.
_CHUNK_ALIGNMENT = 128
_ELEMENTWISE_BLOCK = 1024


class LaunchConfig(NamedTuple):
    block_m: int
    block_n: int
    splits: int
    warps: int
    stages: int


# Per SM major; any other takes ``DEFAULT_LAUNCH_CONFIG``. Each holds a ``[block_m, head_dim]`` query tile and a
# ``[block_m, head_dim / splits]`` accumulator.
LAUNCH_CONFIGS = {10: LaunchConfig(block_m=128, block_n=32, splits=2, warps=8, stages=2)}
DEFAULT_LAUNCH_CONFIG = LaunchConfig(block_m=64, block_n=32, splits=2, warps=8, stages=2)


def launch_config(device: torch.device) -> LaunchConfig:
    return LAUNCH_CONFIGS.get(torch.cuda.get_device_capability(device)[0], DEFAULT_LAUNCH_CONFIG)


def _fits_shared_memory(device: torch.device, head_dim: int, element_bytes: int) -> bool:
    """The forward's query tile and each pipeline stage's key tile and value slice, against the block's limit (99 KiB
    on compute capability 12.x holds none of them at width 512)."""
    config = launch_config(device)
    tiles = config.block_m * head_dim + config.stages * config.block_n * (head_dim + head_dim // config.splits)
    return tiles * element_bytes <= torch.cuda.get_device_properties(device).shared_memory_per_block_optin


def supports_wide_head_attention(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> bool:
    """CUDA self-attention in 16 bits, query/key and value of one power-of-two width whose tiles fit the GPU's shared
    memory and whose head dimension is contiguous, query heads in whole groups over the K/V heads."""
    head_dim = query.shape[-1]
    return (
        query.is_cuda
        and query.dtype in SUPPORTED_DTYPES
        and query.stride(-1) == key.stride(-1) == value.stride(-1) == 1
        and key.dtype == value.dtype == query.dtype
        and key.shape[-1] == value.shape[-1] == head_dim
        and head_dim >= 64
        and head_dim & (head_dim - 1) == 0
        and query.shape[-2] == key.shape[-2] == value.shape[-2]
        and key.shape[1] == value.shape[1]
        and query.shape[1] % key.shape[1] == 0
        and _fits_shared_memory(query.device, head_dim, query.element_size())
    )


@triton.jit(do_not_specialize=_FORWARD_RUNTIME_ARGUMENTS)
def _forward_kernel(
    Q, K, V, OUT, LSE, STARTS, seq, heads, group, scale_log2,
    stride_qb, stride_qh, stride_qs, stride_kb, stride_kh, stride_ks, stride_vb, stride_vh, stride_vs,
    stride_ob, stride_oh, stride_os,
    HEAD_DIM: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, COLUMNS: tl.constexpr,
):  # fmt: skip
    """One query tile, head and column slice; writes the output slice and the base-2 logsumexp of the scaled scores.
    The last tiles, which attend the most keys, launch first."""
    tile = tl.cdiv(seq, BLOCK_M) - 1 - tl.program_id(0)
    batch, head = tl.program_id(1) // heads, tl.program_id(1) % heads
    batch, kv_head = batch.to(tl.int64), (head // group).to(tl.int64)
    columns = tl.program_id(2) * COLUMNS + tl.arange(0, COLUMNS)
    dims = tl.arange(0, HEAD_DIM)
    rows = tile * BLOCK_M + tl.arange(0, BLOCK_M)
    row_ok = rows < seq
    rows = rows.to(tl.int64)
    k = K + batch * stride_kb + kv_head * stride_kh
    v = V + batch * stride_vb + kv_head * stride_vh
    query = tl.load(
        Q + batch * stride_qb + head * stride_qh + rows[:, None] * stride_qs + dims[None, :],
        mask=row_ok[:, None],
        other=0.0,
    )
    starts = tl.load(STARTS + batch * seq + rows, mask=row_ok, other=0)
    first_key = tl.min(tl.where(row_ok, starts, seq), axis=0) // BLOCK_N * BLOCK_N

    row_max = tl.full([BLOCK_M], _NO_SCORE, dtype=tl.float32)
    row_sum = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, COLUMNS], dtype=tl.float32)
    for key_start in range(first_key, tl.minimum((tile + 1) * BLOCK_M, seq), BLOCK_N):
        keys = key_start + tl.arange(0, BLOCK_N)
        key_ok = keys < seq
        keys = keys.to(tl.int64)
        key = tl.load(k + keys[:, None] * stride_ks + dims[None, :], mask=key_ok[:, None], other=0.0)
        scores = tl.dot(query, tl.trans(key))
        allowed = (keys[None, :] <= rows[:, None]) & (keys[None, :] >= starts[:, None])
        scores = tl.where(allowed, scores * scale_log2, float("-inf"))
        new_max = tl.maximum(row_max, tl.max(scores, axis=1))
        probs = tl.exp2(scores - new_max[:, None])
        rescale = tl.exp2(row_max - new_max)
        row_sum = row_sum * rescale + tl.sum(probs, axis=1)
        row_max = new_max
        value = tl.load(v + keys[:, None] * stride_vs + columns[None, :], mask=key_ok[:, None], other=0.0)
        acc = tl.dot(probs.to(value.dtype), value, acc * rescale[:, None])

    stats = (batch * heads + head) * seq + rows
    tl.store(LSE + stats, row_max + tl.log2(row_sum), mask=row_ok & (tl.program_id(2) == 0))
    out = OUT + batch * stride_ob + head * stride_oh + rows[:, None] * stride_os + columns[None, :]
    tl.store(out, (acc / row_sum[:, None]).to(OUT.dtype.element_ty), mask=row_ok[:, None])


@triton.jit(do_not_specialize=_SCORE_RUNTIME_ARGUMENTS)
def _score_gradients_kernel(
    SCORES, GRAD_PROBS, LSE, DELTA, STARTS, PROBS, GRAD_SCORES, chunk, first_position, first_key, keys, scale_log2,
    scale, BLOCK: tl.constexpr,
):  # fmt: skip
    """Over one row of a chunk's ``[rows, keys]`` fp32 scores and probability gradients: the 16-bit probabilities and
    score gradients, zero outside the row's document and past its position."""
    row = tl.program_id(0).to(tl.int64)
    columns = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    column_ok = columns < keys
    position = first_position + row % chunk
    key_positions = first_key + columns
    allowed = column_ok & (key_positions <= position) & (key_positions >= tl.load(STARTS + row))
    offsets = row * keys + columns
    scores = tl.load(SCORES + offsets, mask=column_ok, other=0.0)
    probs = tl.where(allowed, tl.exp2(scores * scale_log2 - tl.load(LSE + row)), 0.0)
    grad_probs = tl.load(GRAD_PROBS + offsets, mask=column_ok, other=0.0)
    grad_scores = probs * (grad_probs - tl.load(DELTA + row)) * scale
    tl.store(PROBS + offsets, probs.to(PROBS.dtype.element_ty), mask=column_ok)
    tl.store(GRAD_SCORES + offsets, grad_scores.to(GRAD_SCORES.dtype.element_ty), mask=column_ok)


def _strides(tensor: torch.Tensor) -> tuple[int, int, int]:
    """Batch, head and token strides of ``[B, H, S, D]``."""
    return tensor.stride(0), tensor.stride(1), tensor.stride(2)


def _chunk_rows(batch: int, heads: int, seq: int) -> int:
    rows = BACKWARD_SCORE_BUDGET_BYTES // (batch * heads * seq * _BACKWARD_BYTES_PER_SCORE)
    return max(_CHUNK_ALIGNMENT, rows // _CHUNK_ALIGNMENT * _CHUNK_ALIGNMENT)


def _grouped(tensor: torch.Tensor, kv_heads: int, start: int, end: int) -> torch.Tensor:
    """``[B, H, S, ...]`` positions ``start:end`` as ``[B * H_kv, group * (end - start), ...]``, each K/V head's query
    heads stacked on the row axis."""
    batch, heads = tensor.shape[:2]
    return tensor[:, :, start:end].reshape(batch * kv_heads, heads // kv_heads * (end - start), *tensor.shape[3:])


class _WideHeadAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, value, starts, scale):
        batch, heads, seq, head_dim = query.shape
        config = launch_config(query.device)
        out = query.new_empty(batch, seq, heads, head_dim).transpose(1, 2)
        lse = torch.empty(batch, heads, seq, dtype=torch.float32, device=query.device)
        _forward_kernel[(triton.cdiv(seq, config.block_m), batch * heads, config.splits)](
            query, key, value, out, lse, starts, seq, heads, heads // key.shape[1], scale * math.log2(math.e),
            *_strides(query), *_strides(key), *_strides(value), *_strides(out),
            HEAD_DIM=head_dim, BLOCK_M=config.block_m, BLOCK_N=config.block_n, COLUMNS=head_dim // config.splits,
            num_warps=config.warps, num_stages=config.stages,
        )  # fmt: skip
        ctx.save_for_backward(query, key, value, out, lse, starts)
        ctx.scale = scale
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        query, key, value, out, lse, starts = ctx.saved_tensors
        batch, heads, seq, head_dim = query.shape
        kv_heads = key.shape[1]
        group = heads // kv_heads
        keys_of = key.reshape(batch * kv_heads, seq, head_dim)
        values_of = value.reshape(batch * kv_heads, seq, head_dim)
        grad_query = torch.empty_like(query)
        grad_key = torch.zeros(batch * kv_heads, seq, head_dim, dtype=torch.float32, device=query.device)
        grad_value = torch.zeros_like(grad_key)
        chunk = _chunk_rows(batch, heads, seq)
        # Documents start no later than their tokens, so a chunk's earliest key is its first token's start.
        first_keys = starts[:, ::chunk].amin(dim=0).tolist()
        for first_position, first_key in zip(range(0, seq, chunk), first_keys, strict=True):
            end = min(first_position + chunk, seq)
            rows = end - first_position
            query_rows = _grouped(query, kv_heads, first_position, end)
            grad_rows = _grouped(grad_out, kv_heads, first_position, end)
            delta = torch.linalg.vecdot(grad_rows.float(), _grouped(out, kv_heads, first_position, end).float())
            keys_in, values_in = keys_of[:, first_key:end], values_of[:, first_key:end]
            scores = bmm_fp32(query_rows, keys_in.transpose(1, 2))
            grad_probs = bmm_fp32(grad_rows, values_in.transpose(1, 2))
            probs, grad_scores = (
                torch.empty_like(scores, dtype=query.dtype),
                torch.empty_like(scores, dtype=query.dtype),
            )
            row_starts = starts[:, None, None, first_position:end].expand(batch, kv_heads, group, rows)
            _score_gradients_kernel[(scores.shape[0] * scores.shape[1], triton.cdiv(end - first_key, _ELEMENTWISE_BLOCK))](
                scores, grad_probs, _grouped(lse[..., None], kv_heads, first_position, end), delta,
                row_starts.contiguous(), probs, grad_scores, rows, first_position, first_key, end - first_key,
                ctx.scale * math.log2(math.e), ctx.scale, BLOCK=_ELEMENTWISE_BLOCK,
            )  # fmt: skip
            bmm_fp32(probs.transpose(1, 2), grad_rows, out=grad_value[:, first_key:end])
            bmm_fp32(grad_scores.transpose(1, 2), query_rows, out=grad_key[:, first_key:end])
            grad_query[:, :, first_position:end] = torch.bmm(grad_scores, keys_in).view(batch, heads, rows, head_dim)
        return grad_query, grad_key.view_as(key).to(key.dtype), grad_value.view_as(value).to(value.dtype), None, None


def wide_head_attention(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, document_starts: torch.Tensor, scale: float
) -> torch.Tensor:
    """Each query attends the keys of its own document up to itself. ``query`` is ``[B, H, S, D]``, ``key`` and
    ``value`` ``[B, H_kv, S, D]``; ``document_starts`` is int32 ``[B, S]``, each token's document's first position.
    Returns ``[B, S, H, D]``. The backward reads the chunk starts to the host once."""
    return _WideHeadAttention.apply(query, key, value, document_starts, scale).transpose(1, 2)


def warm_wide_head_attention(
    heads: int, kv_heads: int, head_dim: int, scale: float, *, dtype: torch.dtype, device: torch.device
) -> None:
    """Compile the forward and the backward's kernel for one call geometry the kernel supports; lengths and positions
    are runtime arguments, so no later row compiles another."""
    seq = 3
    query = torch.zeros(1, heads, seq, head_dim, dtype=dtype, device=device, requires_grad=True)
    key, value = (
        torch.zeros(1, kv_heads, seq, head_dim, dtype=dtype, device=device, requires_grad=True) for _ in "kv"
    )
    if not supports_wide_head_attention(query, key, value):
        return
    starts = torch.zeros(1, seq, dtype=torch.int32, device=device)
    wide_head_attention(query, key, value, starts, scale).sum().backward()

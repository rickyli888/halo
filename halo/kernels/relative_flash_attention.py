"""Exact flash attention for Inkling 2's layers, forward and backward in Triton: each score takes the relative logit at
its distance (none at or past the extent), each query's softmax takes its sink logit, a zero-value column, in its
normalizer, and a query reaches keys from its first key (document start or window edge) to itself. Every batch row
runs in one launch, tiles the bounds put out of reach are skipped, and no ``[q_len, kv_len]`` plane is built. Every
output element has one writer, so the gradients repeat bit for bit; a full layer may run its far field on FA4."""

from __future__ import annotations

import functools
import math
from types import ModuleType
from typing import NamedTuple

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.kernels.jit_cache import ensure_fa4_kernel_cache_env

SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)
SUPPORTED_HEAD_DIMS = (32, 64, 128)
# The head widths FA4's SM100 kernels take that the relative flash kernel takes too.
FAR_FIELD_HEAD_DIMS = (64, 128)
# Rows of at most this many relative extents keep the kernel alone, which is faster than the split there.
FAR_FIELD_MIN_EXTENTS = 2
_LOG2E = tl.constexpr(math.log2(math.e))
_NO_SCORE = tl.constexpr(-1.0e30)
# Lengths change per micro-batch, and with them the batch strides; specialized, a length's divisibility class would
# compile a binary mid-run. A batch stride of the head-width tensors is a multiple of the width, so it stays specialized
# and keeps their tiles' alignment known.
_INPUT_RUNTIME_ARGUMENTS = ["seq", "lane_rows", "lane_stride"]
_ROW_BLOCK = 64
# The 16-bit elements of one 16-byte load, the widest a tile's load takes.
_LOAD_WIDTH = 8
_LOAD = tl.constexpr(_LOAD_WIDTH)
# Triton vectorizes the logits' loads only where the extent is a known multiple of 16, the most it tracks.
_EXTENT_MULTIPLE = 16
# CUDA's limit on a launch grid's second axis, which spans batch rows times heads.
_MAX_GRID_ROWS = 65535


class RelativeLogits(NamedTuple):
    """Relative logits as their factors: query ``q``'s logit at distance ``d`` is ``(states @ profiles)[b, h, q, d]``,
    ``states`` ``[B, H, S, rank]`` and ``profiles`` ``[rank, extent]``."""

    states: torch.Tensor
    profiles: torch.Tensor

    @property
    def extent(self) -> int:
        return self.profiles.shape[-1]


class LaunchConfig(NamedTuple):
    """Each kernel's query tile (``_m``) and key tile (``_n``): the key-major backward walks query tiles over one key
    tile, the forward and the query-major backward key tiles over one query tile."""

    forward_m: int
    forward_n: int
    key_values_m: int
    key_values_n: int
    query_m: int
    query_n: int
    warps: int
    stages: int


# Per SM major the kernel is tuned for, and whether the call is banded (a window shorter than the row). A row within its
# window has too few wide key tiles to fill the GPU. A GPU of another major runs FlexAttention.
LAUNCH_CONFIGS = {
    (10, False): LaunchConfig(64, 32, 64, 64, 64, 32, warps=8, stages=2),
    (10, True): LaunchConfig(64, 32, 64, 128, 64, 32, warps=8, stages=2),
}


def launch_config(device: torch.device, banded: bool) -> LaunchConfig:
    return LAUNCH_CONFIGS[torch.cuda.get_device_capability(device)[0], banded]


def is_tuned_device(device: torch.device) -> bool:
    return device.type == "cuda" and (torch.cuda.get_device_capability(device)[0], False) in LAUNCH_CONFIGS


def supports_relative_flash_attention(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, extent: int
) -> bool:
    """Self-attention on a GPU the tiles are tuned for, in 16 bits at a head width they take, query heads in whole
    groups over the K/V heads, a relative extent the logits' layout takes; unit stride on the last axis of the query,
    keys and values, which the tiles read as rows; and batch rows times heads within the launch grid's second axis."""
    return (
        is_tuned_device(query.device)
        and query.dtype in SUPPORTED_DTYPES
        and key.dtype == value.dtype == query.dtype
        and query.shape[-1] in SUPPORTED_HEAD_DIMS
        and key.shape[-1] == value.shape[-1] == query.shape[-1]
        and key.shape[1] == value.shape[1]
        and query.shape[1] % key.shape[1] == 0
        and extent % _EXTENT_MULTIPLE == 0
        and all(tensor.stride(-1) == 1 for tensor in (query, key, value))
        and query.shape[0] * query.shape[1] <= _MAX_GRID_ROWS
    )


@triton.jit
def _logit_rows(LOGITS, batch, head, heads, rows, lane_rows, lane_stride, extent):
    """Each query's row of the logits :func:`_aligned_logits` lays out."""
    row = (rows % _LOAD).to(tl.int64) * lane_stride + (batch * heads + head) * lane_rows + rows // _LOAD
    return LOGITS + row * (extent + _LOAD)


@triton.jit
def _logit_columns(rows, keys, seq, extent, MASKED: tl.constexpr):
    """``[rows, keys]``: each key's column in its query's row of logits, and whether the row holds it. Both bounds are
    multiples of the load width, as a key tile's start is, so no load straddles one and the tile loads whole vectors.
    An unmasked tile lies before ``seq``, no key past its query."""
    group = rows // _LOAD * _LOAD
    held = keys[None, :] >= (group - extent)[:, None]
    if MASKED:
        held = held & (keys[None, :] < (group + _LOAD)[:, None]) & (rows < seq)[:, None]
    return keys[None, :] - (group - extent)[:, None], held


@triton.jit
def _log2_scores(query, key, rows, keys, starts, key_ok, logit_rows, seq, scale_log2, extent, MASKED: tl.constexpr,
                 NEAR: tl.constexpr):  # fmt: skip
    """``[rows, keys]`` int32-indexed scores in base 2: each scaled dot product plus, when ``NEAR``, its relative logit
    within ``extent``; when ``MASKED``, -inf where the key is out of the row's reach. An unmasked tile is wholly in
    every row's reach."""
    scores = tl.dot(query, tl.trans(key)) * scale_log2
    if NEAR:
        columns, held = _logit_columns(rows, keys, seq, extent, MASKED)
        logits = tl.load(logit_rows[:, None] + columns, mask=held, other=0.0)
        scores += logits.to(tl.float32) * _LOG2E
    if MASKED:
        allowed = (keys[None, :] <= rows[:, None]) & (keys[None, :] >= starts[:, None]) & key_ok[None, :]
        scores = tl.where(allowed, scores, float("-inf"))
    return scores


@triton.jit
def _key_tile_ok(VALID, batch, seq, keys):
    return (keys < seq) & (tl.load(VALID + batch * seq + keys, mask=keys < seq, other=0) != 0)


@triton.jit
def _key_value_tiles(k, v, VALID, batch, seq, keys, stride_ks, stride_vs, dims, MASKED: tl.constexpr):
    """A key tile's keys, values and valid keys; an unmasked tile lies wholly before ``seq`` and loads unpredicated."""
    offsets = keys.to(tl.int64)
    key_rows = k + offsets[:, None] * stride_ks + dims[None, :]
    value_rows = v + offsets[:, None] * stride_vs + dims[None, :]
    if MASKED:
        key_ok = _key_tile_ok(VALID, batch, seq, keys)
        key = tl.load(key_rows, mask=key_ok[:, None], other=0.0)
        value = tl.load(value_rows, mask=key_ok[:, None], other=0.0)
    else:
        key_ok = keys < seq
        key = tl.load(key_rows)
        value = tl.load(value_rows)
    return key, value, key_ok


@triton.jit
def _tile_keys(key_start, BLOCK_N: tl.constexpr):
    """A key tile's keys. ``key_start`` is a multiple of ``BLOCK_N`` already; rounding it shows the compiler so, which
    the logits' loads need to vectorize."""
    return key_start // BLOCK_N * BLOCK_N + tl.arange(0, BLOCK_N)


@triton.jit
def _clamp(value, lo, hi):
    return tl.minimum(tl.maximum(value, lo), hi)


@triton.jit
def _key_segments(FIRST, PADDED, batch, seq, tile_start, starts, extent, BLOCK_M: tl.constexpr,
                  BLOCK_N: tl.constexpr):  # fmt: skip
    """A query tile's key-tile bounds ``lo <= unmasked <= near <= masked <= hi``: tiles in ``[unmasked, masked)`` are
    in every row's reach, and those before ``near`` past every row's extent. Rows past ``seq`` (first key ``seq``)
    and a padded batch row leave nothing unmasked."""
    lo = tl.load(FIRST + batch * seq + tile_start) // BLOCK_N * BLOCK_N
    hi = tl.minimum(tile_start + BLOCK_M, seq)
    unmasked = _clamp(tl.cdiv(tl.max(starts, axis=0), BLOCK_N) * BLOCK_N, lo, hi)
    masked = _clamp((tile_start + 1) // BLOCK_N * BLOCK_N, unmasked, hi)
    masked = tl.where(tl.load(PADDED + batch) != 0, unmasked, masked)
    near = _clamp(tl.maximum(tile_start - extent + 1, 0) // BLOCK_N * BLOCK_N, unmasked, masked)
    return lo, unmasked, near, masked, hi


@triton.jit
def _forward_step(
    acc, row_max, row_sum, query, k, v, VALID, batch, seq, key_start, rows, starts, logit_rows, scale_log2, extent,
    stride_ks, stride_vs, dims, BLOCK_N: tl.constexpr, MASKED: tl.constexpr, NEAR: tl.constexpr,
):  # fmt: skip
    keys = _tile_keys(key_start, BLOCK_N)
    key, value, key_ok = _key_value_tiles(k, v, VALID, batch, seq, keys, stride_ks, stride_vs, dims, MASKED)
    scores = _log2_scores(query, key, rows, keys, starts, key_ok, logit_rows, seq, scale_log2, extent, MASKED, NEAR)
    new_max = tl.maximum(row_max, tl.max(scores, axis=1))
    probs = tl.exp2(scores - new_max[:, None])
    rescale = tl.exp2(row_max - new_max)
    acc = tl.dot(probs.to(value.dtype), value, acc * rescale[:, None])
    return acc, new_max, row_sum * rescale + tl.sum(probs, axis=1)


@triton.jit(do_not_specialize=[*_INPUT_RUNTIME_ARGUMENTS, "stride_sb"])
def _forward_kernel(
    Q, K, V, LOGITS, SINKS, FIRST, VALID, PADDED, OUT, LSE, seq, heads, group, scale_log2, extent,
    stride_qb, stride_qh, stride_qs, stride_kb, stride_kh, stride_ks, stride_vb, stride_vh, stride_vs,
    lane_rows, lane_stride, stride_sb, stride_sh, stride_ss, stride_ob, stride_oh, stride_os,
    HEAD_DIM: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):  # fmt: skip
    """One query tile of one head; writes the output and the base-2 logsumexp, sink included. The last tiles, which
    reach the most keys, launch first."""
    tile = tl.cdiv(seq, BLOCK_M) - 1 - tl.program_id(0)
    batch, head = (tl.program_id(1) // heads).to(tl.int64), (tl.program_id(1) % heads).to(tl.int64)
    kv_head = head // group
    dims = tl.arange(0, HEAD_DIM)
    tile_start = tile * BLOCK_M
    rows = tile_start + tl.arange(0, BLOCK_M)
    row_ok = rows < seq
    offsets = rows.to(tl.int64)
    starts = tl.load(FIRST + batch * seq + offsets, mask=row_ok, other=seq)
    query = tl.load(
        Q + batch * stride_qb + head * stride_qh + offsets[:, None] * stride_qs + dims[None, :],
        mask=row_ok[:, None],
        other=0.0,
    )
    logit_rows = _logit_rows(LOGITS, batch, head, heads, rows, lane_rows, lane_stride, extent)
    k = K + batch * stride_kb + kv_head * stride_kh
    v = V + batch * stride_vb + kv_head * stride_vh
    lo, unmasked, near, masked, hi = _key_segments(
        FIRST, PADDED, batch, seq, tile_start, starts, extent, BLOCK_M, BLOCK_N
    )

    row_max = tl.full([BLOCK_M], _NO_SCORE, dtype=tl.float32)
    row_sum = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
    for key_start in range(lo, unmasked, BLOCK_N):
        acc, row_max, row_sum = _forward_step(
            acc, row_max, row_sum, query, k, v, VALID, batch, seq, key_start, rows, starts, logit_rows, scale_log2,
            extent, stride_ks, stride_vs, dims, BLOCK_N, True, True,
        )  # fmt: skip
    for key_start in range(unmasked, near, BLOCK_N):
        acc, row_max, row_sum = _forward_step(
            acc, row_max, row_sum, query, k, v, VALID, batch, seq, key_start, rows, starts, logit_rows, scale_log2,
            extent, stride_ks, stride_vs, dims, BLOCK_N, False, False,
        )  # fmt: skip
    for key_start in range(near, masked, BLOCK_N):
        acc, row_max, row_sum = _forward_step(
            acc, row_max, row_sum, query, k, v, VALID, batch, seq, key_start, rows, starts, logit_rows, scale_log2,
            extent, stride_ks, stride_vs, dims, BLOCK_N, False, True,
        )  # fmt: skip
    for key_start in range(masked, hi, BLOCK_N):
        acc, row_max, row_sum = _forward_step(
            acc, row_max, row_sum, query, k, v, VALID, batch, seq, key_start, rows, starts, logit_rows, scale_log2,
            extent, stride_ks, stride_vs, dims, BLOCK_N, True, True,
        )  # fmt: skip

    sink = tl.load(SINKS + batch * stride_sb + head * stride_sh + offsets * stride_ss, mask=row_ok, other=0.0)
    sink = sink.to(tl.float32) * _LOG2E
    total_max = tl.maximum(row_max, sink)
    keep = tl.exp2(row_max - total_max)
    total = row_sum * keep + tl.exp2(sink - total_max)
    tl.store(LSE + (batch * heads + head) * seq + offsets, total_max + tl.log2(total), mask=row_ok)
    out = OUT + batch * stride_ob + head * stride_oh + offsets[:, None] * stride_os + dims[None, :]
    tl.store(out, (acc * (keep / total)[:, None]).to(OUT.dtype.element_ty), mask=row_ok[:, None])


@triton.jit(do_not_specialize=["seq", "stride_sb", "stride_gsb"])
def _delta_kernel(
    OUT, GRAD_OUT, LSE, SINKS, DELTA, GRAD_SINKS, seq, heads, stride_ob, stride_oh, stride_os, stride_sb, stride_sh,
    stride_ss, stride_gsb, stride_gsh, stride_gss, HEAD_DIM: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    """Per query, ``delta = dO . O`` and the sink logit's gradient ``-p_sink * delta``. ``GRAD_OUT`` shares the
    output's strides."""
    batch, head = (tl.program_id(1) // heads).to(tl.int64), (tl.program_id(1) % heads).to(tl.int64)
    rows = (tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
    row_ok = rows < seq
    dims = tl.arange(0, HEAD_DIM)
    offsets = batch * stride_ob + head * stride_oh + rows[:, None] * stride_os + dims[None, :]
    out = tl.load(OUT + offsets, mask=row_ok[:, None], other=0.0).to(tl.float32)
    grad_out = tl.load(GRAD_OUT + offsets, mask=row_ok[:, None], other=0.0).to(tl.float32)
    delta = tl.sum(out * grad_out, axis=1)
    stats = (batch * heads + head) * seq + rows
    tl.store(DELTA + stats, delta, mask=row_ok)
    sink = tl.load(SINKS + batch * stride_sb + head * stride_sh + rows * stride_ss, mask=row_ok, other=0.0)
    sink_share = tl.exp2(sink.to(tl.float32) * _LOG2E - tl.load(LSE + stats, mask=row_ok, other=0.0))
    grad_sinks = GRAD_SINKS + batch * stride_gsb + head * stride_gsh + rows * stride_gss
    tl.store(grad_sinks, (-sink_share * delta).to(GRAD_SINKS.dtype.element_ty), mask=row_ok)


@triton.jit
def _key_values_step(
    grad_key, grad_value, key, value, keys, key_ok, Q, GRAD_OUT, LSE, DELTA, FIRST, LOGITS, GRAD_LOGITS, batch, head,
    heads, seq, query_start, scale_log2, extent, stride_qb, stride_qh, stride_qs, lane_rows, lane_stride, stride_ob,
    stride_oh, stride_os, dims, BLOCK_M: tl.constexpr, MASKED: tl.constexpr, NEAR: tl.constexpr, WITHIN: tl.constexpr,
):  # fmt: skip
    rows = query_start + tl.arange(0, BLOCK_M)
    offsets = rows.to(tl.int64)
    query_rows = Q + batch * stride_qb + head * stride_qh + offsets[:, None] * stride_qs + dims[None, :]
    grad_out_rows = GRAD_OUT + batch * stride_ob + head * stride_oh + offsets[:, None] * stride_os + dims[None, :]
    stats = (batch * heads + head) * seq + offsets
    if MASKED:
        row_ok = rows < seq
        query = tl.load(query_rows, mask=row_ok[:, None], other=0.0)
        grad_out = tl.load(grad_out_rows, mask=row_ok[:, None], other=0.0)
        lse = tl.load(LSE + stats, mask=row_ok, other=0.0)
        delta = tl.load(DELTA + stats, mask=row_ok, other=0.0)
        starts = tl.load(FIRST + batch * seq + offsets, mask=row_ok, other=seq)
    else:
        # An unmasked query tile lies wholly before ``seq``.
        query = tl.load(query_rows)
        grad_out = tl.load(grad_out_rows)
        lse = tl.load(LSE + stats)
        delta = tl.load(DELTA + stats)
        starts = rows
    logit_rows = _logit_rows(LOGITS, batch, head, heads, rows, lane_rows, lane_stride, extent)
    scores = _log2_scores(query, key, rows, keys, starts, key_ok, logit_rows, seq, scale_log2, extent, MASKED, NEAR)
    probs = tl.exp2(scores - lse[:, None])
    grad_value = tl.dot(tl.trans(probs.to(grad_out.dtype)), grad_out, grad_value)
    grad_probs = tl.dot(grad_out, tl.trans(value))
    grad_scores = probs * (grad_probs - delta[:, None])
    if WITHIN:
        grad_logit_rows = _logit_rows(GRAD_LOGITS, batch, head, heads, rows, lane_rows, lane_stride, extent)
        columns, held = _logit_columns(rows, keys, seq, extent, MASKED)
        tl.store(grad_logit_rows[:, None] + columns, grad_scores.to(GRAD_LOGITS.dtype.element_ty), mask=held)
    grad_key = tl.dot(tl.trans(grad_scores.to(query.dtype)), query, grad_key)
    return grad_key, grad_value


@triton.jit(do_not_specialize=_INPUT_RUNTIME_ARGUMENTS)
def _key_values_kernel(
    Q, K, V, LOGITS, FIRST, LAST, VALID, PADDED, GRAD_OUT, LSE, DELTA, GRAD_K, GRAD_V, GRAD_LOGITS, seq, heads,
    group, scale, scale_log2, extent, stride_qb, stride_qh, stride_qs, stride_kb, stride_kh, stride_ks, stride_vb,
    stride_vh, stride_vs, lane_rows, lane_stride, stride_ob, stride_oh, stride_os, stride_dkb, stride_dkh, stride_dks,
    stride_dvb, stride_dvh, stride_dvs,
    HEAD_DIM: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, WITHIN: tl.constexpr,
):  # fmt: skip
    """One key tile of one K/V head: its key and value gradients over every query of the head's group that reaches
    it, from the tile's start to the last query whose first key is at or before the tile's end. Where every reachable
    key is ``WITHIN`` the extent, also those queries' score gradients. Query tiles in ``[unmasked, masked)`` reach
    every key of the tile, and those from ``far`` on lie past the extent of all of them."""
    kv_heads = heads // group
    batch, kv_head = (tl.program_id(1) // kv_heads).to(tl.int64), (tl.program_id(1) % kv_heads).to(tl.int64)
    dims = tl.arange(0, HEAD_DIM)
    tile_start = tl.program_id(0) * BLOCK_N
    tile_end = tl.minimum(tile_start + BLOCK_N, seq)
    keys = tile_start + tl.arange(0, BLOCK_N)
    key_ok = _key_tile_ok(VALID, batch, seq, keys)
    offsets = keys.to(tl.int64)
    key = tl.load(K + batch * stride_kb + kv_head * stride_kh + offsets[:, None] * stride_ks + dims[None, :],
                  mask=key_ok[:, None], other=0.0)  # fmt: skip
    value = tl.load(V + batch * stride_vb + kv_head * stride_vh + offsets[:, None] * stride_vs + dims[None, :],
                    mask=key_ok[:, None], other=0.0)  # fmt: skip
    lo = tile_start // BLOCK_M * BLOCK_M
    hi = tl.load(LAST + batch * seq + tile_end - 1) + 1
    unmasked = _clamp(tl.cdiv(tile_start + BLOCK_N - 1, BLOCK_M) * BLOCK_M, lo, hi)
    masked = _clamp((tl.load(LAST + batch * seq + tile_start) + 1) // BLOCK_M * BLOCK_M, unmasked, hi)
    whole = (tl.load(PADDED + batch) == 0) & (tile_start + BLOCK_N <= seq)
    masked = tl.where(whole, masked, unmasked)
    far = _clamp(tl.cdiv(tile_start + BLOCK_N - 1 + extent, BLOCK_M) * BLOCK_M, unmasked, masked)
    grad_key = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)
    grad_value = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)
    for member in range(group):
        head = kv_head * group + member
        for query_start in range(lo, unmasked, BLOCK_M):
            grad_key, grad_value = _key_values_step(
                grad_key, grad_value, key, value, keys, key_ok, Q, GRAD_OUT, LSE, DELTA, FIRST, LOGITS, GRAD_LOGITS,
                batch, head, heads, seq, query_start, scale_log2, extent, stride_qb, stride_qh, stride_qs, lane_rows,
                lane_stride, stride_ob, stride_oh, stride_os, dims, BLOCK_M, True, True, WITHIN,
            )  # fmt: skip
        for query_start in range(unmasked, far, BLOCK_M):
            grad_key, grad_value = _key_values_step(
                grad_key, grad_value, key, value, keys, key_ok, Q, GRAD_OUT, LSE, DELTA, FIRST, LOGITS, GRAD_LOGITS,
                batch, head, heads, seq, query_start, scale_log2, extent, stride_qb, stride_qh, stride_qs, lane_rows,
                lane_stride, stride_ob, stride_oh, stride_os, dims, BLOCK_M, False, True, WITHIN,
            )  # fmt: skip
        for query_start in range(far, masked, BLOCK_M):
            grad_key, grad_value = _key_values_step(
                grad_key, grad_value, key, value, keys, key_ok, Q, GRAD_OUT, LSE, DELTA, FIRST, LOGITS, GRAD_LOGITS,
                batch, head, heads, seq, query_start, scale_log2, extent, stride_qb, stride_qh, stride_qs, lane_rows,
                lane_stride, stride_ob, stride_oh, stride_os, dims, BLOCK_M, False, False, WITHIN,
            )  # fmt: skip
        for query_start in range(masked, hi, BLOCK_M):
            grad_key, grad_value = _key_values_step(
                grad_key, grad_value, key, value, keys, key_ok, Q, GRAD_OUT, LSE, DELTA, FIRST, LOGITS, GRAD_LOGITS,
                batch, head, heads, seq, query_start, scale_log2, extent, stride_qb, stride_qh, stride_qs, lane_rows,
                lane_stride, stride_ob, stride_oh, stride_os, dims, BLOCK_M, True, True, WITHIN,
            )  # fmt: skip
    key_out = batch * stride_dkb + kv_head * stride_dkh + offsets[:, None] * stride_dks + dims[None, :]
    tl.store(GRAD_K + key_out, (grad_key * scale).to(GRAD_K.dtype.element_ty), mask=(keys < seq)[:, None])
    value_out = batch * stride_dvb + kv_head * stride_dvh + offsets[:, None] * stride_dvs + dims[None, :]
    tl.store(GRAD_V + value_out, grad_value.to(GRAD_V.dtype.element_ty), mask=(keys < seq)[:, None])


@triton.jit
def _query_step(
    grad_query, query, grad_out, lse, delta, rows, starts, k, v, VALID, batch, seq, key_start, logit_rows,
    grad_logit_rows, scale_log2, extent, stride_ks, stride_vs, dims, BLOCK_N: tl.constexpr, MASKED: tl.constexpr,
    NEAR: tl.constexpr, WITHIN: tl.constexpr,
):  # fmt: skip
    keys = _tile_keys(key_start, BLOCK_N)
    key, value, key_ok = _key_value_tiles(k, v, VALID, batch, seq, keys, stride_ks, stride_vs, dims, MASKED)
    if WITHIN:
        columns, held = _logit_columns(rows, keys, seq, extent, MASKED)
        grad_scores = tl.load(grad_logit_rows[:, None] + columns, mask=held, other=0.0)
        return tl.dot(grad_scores, key, grad_query)
    scores = _log2_scores(query, key, rows, keys, starts, key_ok, logit_rows, seq, scale_log2, extent, MASKED, NEAR)
    probs = tl.exp2(scores - lse[:, None])
    grad_scores = probs * (tl.dot(grad_out, tl.trans(value)) - delta[:, None])
    if NEAR:
        # Each logit is one score's, so its gradient is that score's; a column off the extent has a zero profile.
        columns, held = _logit_columns(rows, keys, seq, extent, MASKED)
        tl.store(grad_logit_rows[:, None] + columns, grad_scores.to(grad_logit_rows.dtype.element_ty), mask=held)
    return tl.dot(grad_scores.to(key.dtype), key, grad_query)


@triton.jit(do_not_specialize=_INPUT_RUNTIME_ARGUMENTS)
def _query_kernel(
    Q, K, V, LOGITS, FIRST, VALID, PADDED, GRAD_OUT, LSE, DELTA, GRAD_Q, GRAD_LOGITS, seq, heads, group, scale,
    scale_log2, extent, stride_qb, stride_qh, stride_qs, stride_kb, stride_kh, stride_ks, stride_vb, stride_vh,
    stride_vs, lane_rows, lane_stride, stride_ob, stride_oh, stride_os, stride_dqb, stride_dqh, stride_dqs,
    HEAD_DIM: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, WITHIN: tl.constexpr,
):  # fmt: skip
    """One query tile of one head: its query gradient over the forward's key segments. The score gradients are those
    :func:`_key_values_kernel` wrote where ``WITHIN``, else computed here and the relative logits' written."""
    tile = tl.cdiv(seq, BLOCK_M) - 1 - tl.program_id(0)
    batch, head = (tl.program_id(1) // heads).to(tl.int64), (tl.program_id(1) % heads).to(tl.int64)
    kv_head = head // group
    dims = tl.arange(0, HEAD_DIM)
    tile_start = tile * BLOCK_M
    rows = tile_start + tl.arange(0, BLOCK_M)
    row_ok = rows < seq
    offsets = rows.to(tl.int64)
    query = tl.load(Q + batch * stride_qb + head * stride_qh + offsets[:, None] * stride_qs + dims[None, :],
                    mask=row_ok[:, None], other=0.0)  # fmt: skip
    grad_out = tl.load(GRAD_OUT + batch * stride_ob + head * stride_oh + offsets[:, None] * stride_os + dims[None, :],
                       mask=row_ok[:, None], other=0.0)  # fmt: skip
    stats = (batch * heads + head) * seq + offsets
    lse = tl.load(LSE + stats, mask=row_ok, other=0.0)
    delta = tl.load(DELTA + stats, mask=row_ok, other=0.0)
    starts = tl.load(FIRST + batch * seq + offsets, mask=row_ok, other=seq)
    logit_rows = _logit_rows(LOGITS, batch, head, heads, rows, lane_rows, lane_stride, extent)
    grad_logit_rows = _logit_rows(GRAD_LOGITS, batch, head, heads, rows, lane_rows, lane_stride, extent)
    k = K + batch * stride_kb + kv_head * stride_kh
    v = V + batch * stride_vb + kv_head * stride_vh
    lo, unmasked, near, masked, hi = _key_segments(
        FIRST, PADDED, batch, seq, tile_start, starts, extent, BLOCK_M, BLOCK_N
    )
    grad_query = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
    for key_start in range(lo, unmasked, BLOCK_N):
        grad_query = _query_step(
            grad_query, query, grad_out, lse, delta, rows, starts, k, v, VALID, batch, seq, key_start, logit_rows,
            grad_logit_rows, scale_log2, extent, stride_ks, stride_vs, dims, BLOCK_N, True, True, WITHIN,
        )  # fmt: skip
    for key_start in range(unmasked, near, BLOCK_N):
        grad_query = _query_step(
            grad_query, query, grad_out, lse, delta, rows, starts, k, v, VALID, batch, seq, key_start, logit_rows,
            grad_logit_rows, scale_log2, extent, stride_ks, stride_vs, dims, BLOCK_N, False, False, WITHIN,
        )  # fmt: skip
    for key_start in range(near, masked, BLOCK_N):
        grad_query = _query_step(
            grad_query, query, grad_out, lse, delta, rows, starts, k, v, VALID, batch, seq, key_start, logit_rows,
            grad_logit_rows, scale_log2, extent, stride_ks, stride_vs, dims, BLOCK_N, False, True, WITHIN,
        )  # fmt: skip
    for key_start in range(masked, hi, BLOCK_N):
        grad_query = _query_step(
            grad_query, query, grad_out, lse, delta, rows, starts, k, v, VALID, batch, seq, key_start, logit_rows,
            grad_logit_rows, scale_log2, extent, stride_ks, stride_vs, dims, BLOCK_N, True, True, WITHIN,
        )  # fmt: skip
    out = GRAD_Q + batch * stride_dqb + head * stride_dqh + offsets[:, None] * stride_dqs + dims[None, :]
    tl.store(out, (grad_query * scale).to(GRAD_Q.dtype.element_ty), mask=row_ok[:, None])


def _strides(tensor: torch.Tensor) -> tuple[int, int, int]:
    """Batch, head and token strides of ``[B, H, S, ...]``."""
    return tensor.stride(0), tensor.stride(1), tensor.stride(2)


def _token_major(tensor: torch.Tensor, *shape: int) -> torch.Tensor:
    """An empty ``[B, H, S, ...]`` view of a ``[B, S, H, ...]`` buffer, the layout the layers' projections take."""
    batch, heads, seq, *rest = shape
    return tensor.new_empty(batch, seq, heads, *rest).transpose(1, 2)


class RowBounds(NamedTuple):
    """Each batch row's reach, int32 ``[B, S]`` but ``padded_rows``: query ``q`` reaches key ``k`` when
    ``first_keys[b, q] <= k <= q`` and ``key_valid[b, k]``. ``first_keys`` is nondecreasing per row;
    ``last_queries[b, k]`` is the last query whose first key is at or before ``k``; ``padded_rows`` ``[B]`` flags a
    row holding an invalid key."""

    first_keys: torch.Tensor
    last_queries: torch.Tensor
    key_valid: torch.Tensor
    padded_rows: torch.Tensor


def build_row_bounds(first_keys: torch.Tensor, key_valid: torch.Tensor) -> RowBounds:
    """``first_keys`` int32 ``[B, S]``, nondecreasing per row; ``key_valid`` int32 ``[B, S]``."""
    keys = torch.arange(first_keys.shape[1], device=first_keys.device, dtype=torch.int32)
    last = torch.searchsorted(first_keys, keys.expand_as(first_keys).contiguous(), right=True, out_int32=True) - 1
    padded = (key_valid == 0).any(dim=-1).to(torch.int32)
    return RowBounds(first_keys.contiguous(), last, key_valid.contiguous(), padded)


def _aligned_profiles(profiles: torch.Tensor) -> torch.Tensor:
    """``[_LOAD_WIDTH, rank, extent + _LOAD_WIDTH]``: per query remainder ``r`` modulo ``_LOAD_WIDTH``, the profiles
    reversed along the distance so that query ``q``'s of key ``k`` sits at column ``k - (q - r) + extent``, zero where
    their distance is out of the extent."""
    extent = profiles.shape[-1]
    reversed_profiles = F.pad(profiles.flip(-1), (_LOAD_WIDTH, _LOAD_WIDTH - 1))
    return reversed_profiles.unfold(-1, extent + _LOAD_WIDTH, 1).transpose(0, 1).flip(0)


def _state_lanes(states: torch.Tensor) -> torch.Tensor:
    """``[B, H, S, rank]`` states as ``[_LOAD_WIDTH, B * H * rows, rank]``: lane ``r`` holds the queries of remainder
    ``r`` modulo ``_LOAD_WIDTH``, the length padded to whole rows."""
    padded = F.pad(states, (0, 0, 0, -states.shape[2] % _LOAD_WIDTH))
    lanes = padded.unflatten(2, (-1, _LOAD_WIDTH)).permute(3, 0, 1, 2, 4)
    return lanes.reshape(_LOAD_WIDTH, -1, states.shape[-1])


def _aligned_logits(states: torch.Tensor, aligned_profiles: torch.Tensor) -> torch.Tensor:
    """The relative logits ``[_LOAD_WIDTH, B * H * rows, extent + _LOAD_WIDTH]``, which a tile of scores reads as
    aligned rows contiguous along the keys: compact logits run backward along them, from another offset each query."""
    return torch.bmm(_state_lanes(states), aligned_profiles)


def _state_gradients(
    grad_logits: torch.Tensor, aligned_profiles: torch.Tensor, batch: int, heads: int, seq: int
) -> torch.Tensor:
    """The ``[B, H, S, rank]`` states' gradient, token-major, from their logits'."""
    grads = torch.bmm(grad_logits, aligned_profiles.transpose(1, 2))
    grads = grads.view(_LOAD_WIDTH, batch, heads, -1, grads.shape[-1]).permute(1, 3, 0, 2, 4)
    return grads.flatten(1, 2)[:, :seq].transpose(1, 2)


def _forward(query, key, value, states, profiles, sinks, first_keys, key_valid, padded_rows, scale, reach):
    """The output ``[B, H, S, D]`` over a token-major buffer, and the fp32 log-sum-exp ``[B, H, S]``, from the relative
    states and their aligned profiles."""
    batch, heads, seq, head_dim = query.shape
    config = launch_config(query.device, banded=reach < seq)
    out = _token_major(query, *query.shape)
    lse = torch.empty(batch, heads, seq, dtype=torch.float32, device=query.device)
    logits = _aligned_logits(states, profiles)
    grid = (triton.cdiv(seq, config.forward_m), batch * heads)
    _forward_kernel[grid](
        query, key, value, logits, sinks, first_keys, key_valid, padded_rows, out, lse, seq, heads,
        heads // key.shape[1], scale * math.log2(math.e), logits.shape[-1] - _LOAD_WIDTH,
        *_strides(query), *_strides(key), *_strides(value), triton.cdiv(seq, _LOAD_WIDTH), logits.shape[1],
        *_strides(sinks), *_strides(out), HEAD_DIM=head_dim, BLOCK_M=config.forward_m, BLOCK_N=config.forward_n,
        num_warps=config.warps, num_stages=config.stages,
    )  # fmt: skip
    return out, lse


def _backward(
    query, key, value, states, profiles, sinks, first_keys, last_queries, key_valid, padded_rows, out, lse, grad_out,
    scale, reach, trains_profiles,
):  # fmt: skip
    """The query, key, value, relative-states, aligned-profiles (None unless ``trains_profiles``) and sinks gradients
    from the output and the base-2 log-sum-exp the softmax normalized by."""
    batch, heads, seq, head_dim = query.shape
    kv_heads = key.shape[1]
    config = launch_config(query.device, banded=reach < seq)
    if grad_out.stride() != out.stride():
        grad_out = torch.empty_like(out).copy_(grad_out)
    delta = torch.empty_like(lse)
    grad_sinks = torch.empty_like(sinks)
    _delta_kernel[(triton.cdiv(seq, _ROW_BLOCK), batch * heads)](
        out, grad_out, lse, sinks, delta, grad_sinks, seq, heads, *_strides(out), *_strides(sinks),
        *_strides(grad_sinks), HEAD_DIM=head_dim, BLOCK=_ROW_BLOCK,
    )  # fmt: skip
    grad_query = _token_major(query, *query.shape)
    grad_key = _token_major(key, *key.shape)
    grad_value = _token_major(value, *value.shape)
    logits = _aligned_logits(states, profiles)
    extent = logits.shape[-1] - _LOAD_WIDTH
    within = reach <= extent
    # Logits out of every query's reach take no gradient, and no program writes them.
    grad_logits = torch.zeros_like(logits)
    inputs = (
        seq, heads, heads // kv_heads, scale, scale * math.log2(math.e), extent,
        *_strides(query), *_strides(key), *_strides(value), triton.cdiv(seq, _LOAD_WIDTH), logits.shape[1],
        *_strides(out),
    )  # fmt: skip
    _key_values_kernel[(triton.cdiv(seq, config.key_values_n), batch * kv_heads)](
        query, key, value, logits, first_keys, last_queries, key_valid, padded_rows, grad_out, lse, delta,
        grad_key, grad_value, grad_logits, *inputs, *_strides(grad_key), *_strides(grad_value),
        HEAD_DIM=head_dim, BLOCK_M=config.key_values_m, BLOCK_N=config.key_values_n, WITHIN=within,
        num_warps=config.warps, num_stages=config.stages,
    )  # fmt: skip
    _query_kernel[(triton.cdiv(seq, config.query_m), batch * heads)](
        query, key, value, logits, first_keys, key_valid, padded_rows, grad_out, lse, delta, grad_query,
        grad_logits, *inputs, *_strides(grad_query),
        HEAD_DIM=head_dim, BLOCK_M=config.query_m, BLOCK_N=config.query_n, WITHIN=within,
        num_warps=config.warps, num_stages=config.stages,
    )  # fmt: skip
    grad_states = _state_gradients(grad_logits, profiles, batch, heads, seq)
    grad_profiles = torch.bmm(_state_lanes(states).transpose(1, 2), grad_logits) if trains_profiles else None
    return grad_query, grad_key, grad_value, grad_states, grad_profiles, grad_sinks


class _RelativeFlashAttention(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        query,
        key,
        value,
        states,
        profiles,
        sinks,
        first_keys,
        last_queries,
        key_valid,
        padded_rows,
        scale,
        reach,
        replay,
    ):
        if replay:
            out, lse = replay["out"], replay["lse"]
        else:
            out, lse = _forward(
                query, key, value, states, profiles, sinks, first_keys, key_valid, padded_rows, scale, reach
            )
            if replay is not None:
                replay.update(out=out, lse=lse)
        ctx.save_for_backward(
            query, key, value, states, profiles, sinks, first_keys, last_queries, key_valid, padded_rows, out, lse
        )
        ctx.scale, ctx.reach = scale, reach
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        (query, key, value, states, profiles, sinks, first_keys, last_queries, key_valid, padded_rows, out,
         lse) = ctx.saved_tensors  # fmt: skip
        grads = _backward(
            query, key, value, states, profiles, sinks, first_keys, last_queries, key_valid, padded_rows, out, lse,
            grad_out, ctx.scale, ctx.reach, ctx.needs_input_grad[4],
        )  # fmt: skip
        return *grads, None, None, None, None, None, None, None


def relative_flash_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    relative_logits: RelativeLogits,
    sinks: torch.Tensor,
    bounds: RowBounds,
    scale: float,
    reach: int,
    replay: dict | None = None,
) -> torch.Tensor:
    """``query`` ``[B, H, S, D]``, ``key``/``value`` ``[B, H_kv, S, D]``, ``sinks`` ``[B, H, S]``; returns
    ``[B, S, H, D]``. ``reach`` is the most keys a query reaches: the window, or the row within it. Each direction
    builds the relative logits and frees them. An empty ``replay`` takes the output and log-sum-exp, and one holding
    them stands in for the forward kernel on the same inputs, as a checkpoint's recompute does."""
    states, profiles = relative_logits.states, _aligned_profiles(relative_logits.profiles)
    return _RelativeFlashAttention.apply(
        query, key, value, states, profiles, sinks, *bounds, scale, reach, replay
    ).transpose(1, 2)


# --- The far field of a full layer on FA4


@triton.jit(do_not_specialize=["seq", "far_seq", "stride_fb", "stride_lb"])
def _merge_kernel(
    NEAR, NEAR_LSE, FAR, FAR_LSE, OUT, LSE, seq, far_seq, heads, extent, stride_nb, stride_nh, stride_ns, stride_fb,
    stride_fh, stride_fs, stride_lb, stride_lh, stride_ls, stride_ob, stride_oh, stride_os,
    HEAD_DIM: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    """Per query, the softmax over the band and the far field from each one's output and log-sum-exp: the band's in
    base 2 with the sink in its normalizer, the far field's (query ``extent + i`` at row ``i``) in base e. A query
    before ``extent`` has no far field. Writes the merged output and its base-2 log-sum-exp."""
    batch, head = (tl.program_id(1) // heads).to(tl.int64), (tl.program_id(1) % heads).to(tl.int64)
    rows = (tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
    row_ok = rows < seq
    far_rows = rows - extent
    far_ok = row_ok & (far_rows >= 0)
    dims = tl.arange(0, HEAD_DIM)
    stats = (batch * heads + head) * seq + rows
    near_lse = tl.load(NEAR_LSE + stats, mask=row_ok, other=0.0)
    far_lse = tl.load(FAR_LSE + batch * stride_lb + head * stride_lh + far_rows * stride_ls, mask=far_ok,
                      other=float("-inf")) * _LOG2E  # fmt: skip
    top = tl.maximum(near_lse, far_lse)
    total = top + tl.log2(tl.exp2(near_lse - top) + tl.exp2(far_lse - top))
    near = tl.load(NEAR + batch * stride_nb + head * stride_nh + rows[:, None] * stride_ns + dims[None, :],
                   mask=row_ok[:, None], other=0.0)  # fmt: skip
    far = tl.load(FAR + batch * stride_fb + head * stride_fh + far_rows[:, None] * stride_fs + dims[None, :],
                  mask=far_ok[:, None], other=0.0)  # fmt: skip
    out = (
        near.to(tl.float32) * tl.exp2(near_lse - total)[:, None]
        + far.to(tl.float32) * tl.exp2(far_lse - total)[:, None]
    )
    tl.store(OUT + batch * stride_ob + head * stride_oh + rows[:, None] * stride_os + dims[None, :],
             out.to(OUT.dtype.element_ty), mask=row_ok[:, None])  # fmt: skip
    tl.store(LSE + stats, total, mask=row_ok)


@functools.cache
def _flash_attention_4() -> ModuleType | None:
    """flash-attn-4's interface module, or None where it does not import."""
    ensure_fa4_kernel_cache_env()
    try:
        import flash_attn.cute.interface as interface  # noqa: PLC0415 — optional, Blackwell-only dependency
    except ImportError:
        return None
    return interface


def supports_far_field(query: torch.Tensor, extent: int) -> bool:
    """Whether a call the relative flash kernel takes is longer than ``FAR_FIELD_MIN_EXTENTS`` relative extents, at a
    head width FA4 takes, and FA4 imports."""
    return (
        query.shape[2] > FAR_FIELD_MIN_EXTENTS * extent
        and query.shape[-1] in FAR_FIELD_HEAD_DIMS
        and _flash_attention_4() is not None
    )


def _far_field(query, key, value, extent):
    """FA4's ``[B, S, H, D]`` views of the far field: the queries from ``extent`` on, and the keys and values up to
    ``extent`` before the last query, so query ``extent + i`` reaches keys ``0..i`` as a causal row ``i`` does."""
    reach = query.shape[2] - extent
    return query.transpose(1, 2)[:, extent:], key.transpose(1, 2)[:, :reach], value.transpose(1, 2)[:, :reach]


def _split_forward(query, key, value, states, profiles, sinks, first_keys, key_valid, padded_rows, scale):
    batch, heads, seq, head_dim = query.shape
    extent = profiles.shape[-1] - _LOAD_WIDTH
    near, near_lse = _forward(
        query, key, value, states, profiles, sinks, first_keys, key_valid, padded_rows, scale, reach=extent
    )
    far, far_lse = _flash_attention_4()._flash_attn_fwd(
        *_far_field(query, key, value, extent), softmax_scale=scale, causal=True, return_lse=True
    )[:2]
    out = _token_major(query, *query.shape)
    lse = torch.empty_like(near_lse)
    far = far.transpose(1, 2)
    _merge_kernel[(triton.cdiv(seq, _ROW_BLOCK), batch * heads)](
        near, near_lse, far, far_lse, out, lse, seq, seq - extent, heads, extent, *_strides(near), *_strides(far),
        *_strides(far_lse), *_strides(out), HEAD_DIM=head_dim, BLOCK=_ROW_BLOCK,
    )  # fmt: skip
    return out, lse


class _SplitRelativeFlashAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, value, states, profiles, sinks, first_keys, last_queries, key_valid, padded_rows,
                scale, replay):  # fmt: skip
        if replay:
            out, lse = replay["out"], replay["lse"]
        else:
            out, lse = _split_forward(
                query, key, value, states, profiles, sinks, first_keys, key_valid, padded_rows, scale
            )
            if replay is not None:
                replay.update(out=out, lse=lse)
        ctx.save_for_backward(
            query, key, value, states, profiles, sinks, first_keys, last_queries, key_valid, padded_rows, out, lse
        )
        ctx.scale = scale
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        """Each part's backward from the merged output and log-sum-exp, which give every score its share of the
        whole softmax and every query its ``dO . O``."""
        (query, key, value, states, profiles, sinks, first_keys, last_queries, key_valid, padded_rows, out,
         lse) = ctx.saved_tensors  # fmt: skip
        if grad_out.stride() != out.stride():
            grad_out = torch.empty_like(out).copy_(grad_out)
        extent = profiles.shape[-1] - _LOAD_WIDTH
        grad_query, grad_key, grad_value, *grad_others = _backward(
            query, key, value, states, profiles, sinks, first_keys, last_queries, key_valid, padded_rows, out, lse,
            grad_out, ctx.scale, extent, ctx.needs_input_grad[4],
        )  # fmt: skip
        reach = query.shape[2] - extent
        far_lse = (lse[:, :, extent:] * math.log(2)).contiguous()
        far_query, far_key, far_value = _far_field(query, key, value, extent)
        dq, dk, dv = _flash_attention_4()._flash_attn_bwd(
            far_query, far_key, far_value, out.transpose(1, 2)[:, extent:], grad_out.transpose(1, 2)[:, extent:],
            far_lse, softmax_scale=ctx.scale, causal=True, deterministic=True,
        )[:3]  # fmt: skip
        grad_query.transpose(1, 2)[:, extent:] += dq
        grad_key.transpose(1, 2)[:, :reach] += dk
        grad_value.transpose(1, 2)[:, :reach] += dv
        return grad_query, grad_key, grad_value, *grad_others, None, None, None, None, None, None


def split_relative_flash_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    relative_logits: RelativeLogits,
    sinks: torch.Tensor,
    near_bounds: RowBounds,
    scale: float,
    replay: dict | None = None,
) -> torch.Tensor:
    """:func:`relative_flash_attention` of a full layer whose rows each hold one unpadded document, split at the
    relative extent: the keys within it on the relative flash kernel under ``near_bounds`` (the rows' bounds under a
    window of the extent), those past it, which take no relative logit, on FA4's causal kernel. The sink joins the
    band's normalizer. Takes what :func:`supports_far_field` admits; returns ``[B, S, H, D]``. The FA4 backward is
    deterministic, so the gradients repeat bit for bit."""
    states, profiles = relative_logits.states, _aligned_profiles(relative_logits.profiles)
    return _SplitRelativeFlashAttention.apply(
        query, key, value, states, profiles, sinks, *near_bounds, scale, replay
    ).transpose(1, 2)

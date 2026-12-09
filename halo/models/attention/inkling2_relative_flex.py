"""The ``inkling2_relative_flex`` attention: Inkling 2's attention layers with the relative logits read per score at
their compact ``[batch, heads, q_len, rel_extent]`` size, the sinks applied from the softmax normalizer, and
causality, the sliding window, padding and packed documents from each row's first keys. On CUDA in 16 bits the whole
batch runs on the relative flash kernel (``HALO_INKLING2_RELATIVE_FLASH``), a full layer of unpacked rows with its far
field on FA4 (``HALO_INKLING2_FAR_FIELD_FLASH``); otherwise compiled FlexAttention runs one block mask per row. A
KV-cache decode step runs the eager attention."""

from __future__ import annotations

import itertools
import logging
from typing import NamedTuple

import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from torch.nn.attention.flex_attention import AuxRequest, BlockMask, create_block_mask, flex_attention
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, eager_mask, flash_attention_mask
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from halo.env import env_flag
from halo.kernels.relative_flash_attention import (
    RowBounds,
    build_row_bounds,
    relative_flash_attention,
    split_relative_flash_attention,
    supports_far_field,
    supports_relative_flash_attention,
)
from halo.models.gradient_checkpointing import active_recompute_scope, replay_slot

logger = logging.getLogger(__name__)

INKLING2_RELATIVE_FLEX = "inkling2_relative_flex"

# Set on the forward's ``position_ids``, so every layer and the checkpoint recompute share the masks and bounds and
# they are freed with the forward.
_BLOCK_MASKS_ATTR = "_inkling2_relative_flex_block_masks"
_ROW_BOUNDS_ATTR = "_inkling2_relative_flash_bounds"
# Whether a ``position_ids``' rows restart at a document start: False marks rows that each hold one document.
RESTARTS_ATTR = "_inkling2_restarts"

# Inkling-2-Mini's are transformers' copies of Inkling 2's, classes of their own.
_ATTENTION_CLASSES = (
    inkling2_modeling.Inkling2SlidingAttention,
    inkling2_modeling.Inkling2FullAttention,
    inkling2_loop_modeling.Inkling2LoopSlidingAttention,
    inkling2_loop_modeling.Inkling2LoopFullAttention,
)

# Backward tiles of the 16-bit head_dim-128 kernels: the defaults, with a score_mod reading a captured tensor, exceed
# SM100's 227 KiB of shared memory per block. fp32 inputs keep the defaults, whose fp32 accumulation these tiles drop.
_KERNEL_OPTIONS = {"BLOCK_M1": 32, "BLOCK_N1": 64, "BLOCK_M2": 64, "BLOCK_N2": 32}

# The bytes per token and hidden unit Inkling 2's backward needs free past the results its forward keeps: the recompute's
# working set, the gradients and the head, 36 GiB over Inkling-2-Mini's 32,768-token step on one B200.
_BACKWARD_BYTES_PER_TOKEN_UNIT = 512

# FlexAttention's block-sparsity tile.
_TILE = 128
# Dynamo specializes an axis of size 1, so every call is one row of more than one tile: a batch runs row by row, and a
# shorter row is padded to this length.
_MIN_ROW_LENGTH = _TILE + 1

# Every call has one shape family per attention signature (heads, widths, relative extent and scaling of the layer; all
# inputs requiring grad or none), so it compiles twice per signature, a training and a forward-only graph, both at
# warm-up. Dynamic, so each micro-batch's length reuses the graph.
_compiled_flex = torch.compile(flex_attention, dynamic=True)
# Compiled, the mask function fuses into the block reduction, so no dense ``[q_len, kv_len]`` mask is built.
_compiled_block_mask = torch.compile(create_block_mask, dynamic=True)


class _WarmupCall(NamedTuple):
    """What the compiled kernels' guards and launch configs key on: the window picks the flash kernel's backward
    tiles."""

    heads: int
    kv_heads: int
    head_dim: int
    extent: int
    scaling: float
    window: int | None


def _first_keys(position_ids: torch.Tensor, window: int | None, batch: int, length: int) -> torch.Tensor:
    """``[batch, seq]`` int32, the first key each query reaches: the start of its document (the last token at or before
    it whose position is 0), or the edge of the sliding window where that is later."""
    index = torch.arange(length, device=position_ids.device, dtype=torch.int32)
    first = torch.where(position_ids.expand(batch, -1) == 0, index, 0).cummax(dim=-1).values
    if window is not None:
        first = torch.maximum(first, index - (window - 1))
    return first


def uses_relative_flash(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, position_bias: torch.Tensor
) -> bool:
    """Read per call, so a test or an A/B toggles without reinstalling."""
    return env_flag("HALO_INKLING2_RELATIVE_FLASH", True) and supports_relative_flash_attention(
        query, key, value, position_bias
    )


def uses_far_field_flash(query: torch.Tensor, position_bias: torch.Tensor) -> bool:
    """Whether a full layer's call the relative flash kernel takes runs the keys past its relative extent on FA4.
    Read per call, so a test or an A/B toggles without reinstalling."""
    return env_flag("HALO_INKLING2_FAR_FIELD_FLASH", True) and supports_far_field(query, position_bias)


def _holds_one_document_per_row(position_ids: torch.Tensor, padding_mask: torch.Tensor | None) -> bool:
    """Known on the host, so a captured graph reads nothing: no padding mask, and positions marked as restarting
    nowhere."""
    return padding_mask is None and getattr(position_ids, RESTARTS_ATTR, None) is False


def uses_inkling2_recompute_cache() -> bool:
    """Whether a training Inkling 2 layer call keeps work for its backward where the device has room: it runs without
    its checkpoint, or its first pass keeps its attention output and frozen expert GEMM outputs for the recompute.
    Read per call, so a test or an A/B toggles without reinstalling."""
    return env_flag("HALO_INKLING2_RECOMPUTE_CACHE", True)


def inkling2_backward_reserve(tokens: int, hidden: int) -> int:
    """The bytes Inkling 2's backward needs free at a step of ``tokens`` tokens and width ``hidden``; a result kept for
    it leaves this many bytes, or a multiple for a result of lower priority."""
    return tokens * hidden * _BACKWARD_BYTES_PER_TOKEN_UNIT


def _attention_replay(module: torch.nn.Module | None, query: torch.Tensor) -> dict | None:
    """The replay slot of this call's output and fp32 log-sum-exp, or None to run the forward kernel in both passes.
    The attention keeps first: per byte it saves the most recompute, so it leaves the plain reserve. A call outside a
    checkpoint keeps nothing and may pass no module, as the kernel warm-up does."""
    if not uses_inkling2_recompute_cache() or active_recompute_scope() is None:
        return None
    batch, heads, length, head_dim = query.shape
    nbytes = batch * heads * length * (head_dim * query.element_size() + 4)
    reserve = inkling2_backward_reserve(batch * length, module.config.hidden_size)
    return replay_slot(module, "relative flash", nbytes, query.device, reserve)


def _row_bounds(
    position_ids: torch.Tensor, padding_mask: torch.Tensor | None, window: int | None, batch: int, length: int
) -> RowBounds:
    cache = getattr(position_ids, _ROW_BOUNDS_ATTR, None)
    if cache is None:
        cache = {}
        setattr(position_ids, _ROW_BOUNDS_ATTR, cache)
    key = (window, batch, length)
    entry = cache.get(key)
    if entry is not None and entry[0] is padding_mask:
        return entry[1]
    first = _first_keys(position_ids, window, batch, length)
    if padding_mask is None:
        valid = torch.ones(batch, length, dtype=torch.int32, device=first.device)
    else:
        valid = padding_mask.bool().to(torch.int32)
    bounds = build_row_bounds(first, valid)
    cache[key] = (padding_mask, bounds)
    return bounds


def _row_block_mask(first: torch.Tensor, valid: torch.Tensor) -> BlockMask:
    """``first`` and ``valid`` are int32 ``[seq]``. One mask function for every call, so the window and an absent
    padding mask are no guard of either compiled graph. ``valid`` is no bool tensor: with one captured, the fp32
    kernel's products round to about 1e-3 on a row of several tiles."""
    length = first.shape[0]

    def mask_mod(b, h, q_idx, kv_idx):
        return (kv_idx <= q_idx) & (kv_idx >= first[q_idx]) & (valid[kv_idx] > 0)

    with torch.no_grad(), torch.autocast(first.device.type, enabled=False):
        return _compiled_block_mask(mask_mod, B=1, H=None, Q_LEN=length, KV_LEN=length, device=first.device)


def _row_block_masks(
    position_ids: torch.Tensor, padding_mask: torch.Tensor | None, window: int | None, batch: int, length: int
) -> list[BlockMask]:
    """One mask per batch row, each over ``max(length, _MIN_ROW_LENGTH)`` tokens: a padding token past ``length``
    reaches itself alone. ``position_ids`` is ``[batch, seq]`` or one ``[1, seq]`` row every batch row shares."""
    cache = getattr(position_ids, _BLOCK_MASKS_ATTR, None)
    if cache is None:
        cache = {}
        setattr(position_ids, _BLOCK_MASKS_ATTR, cache)
    key = (window, batch, length)
    entry = cache.get(key)
    if entry is not None and entry[0] is padding_mask:
        return entry[1]

    first = _first_keys(position_ids, window, batch, length)
    if padding_mask is None:
        valid = torch.ones(batch, length, dtype=torch.int32, device=first.device)
    else:
        valid = padding_mask.bool().to(torch.int32)
    if length < _MIN_ROW_LENGTH:
        tail = torch.arange(length, _MIN_ROW_LENGTH, device=first.device, dtype=first.dtype)
        first = torch.cat([first, tail.expand(batch, -1)], dim=-1)
        valid = torch.nn.functional.pad(valid, (0, _MIN_ROW_LENGTH - length), value=1)
    # Each row's bounds as tensors of their own: the compiled graph guards on the batch size of a view's base.
    block_masks = [
        _row_block_mask(row_first.clone(), row_valid.clone())
        for row_first, row_valid in zip(first, valid, strict=True)
    ]
    cache[key] = (padding_mask, block_masks)
    return block_masks


def _relative_score_mod(position_bias: torch.Tensor):
    """Adds the ``[1, heads, q_len, rel_extent]`` logits' entry at each score's distance, none at or past
    ``rel_extent``."""
    extent = position_bias.shape[-1]

    def score_mod(score, b, h, q_idx, kv_idx):
        distance = q_idx - kv_idx
        relative = position_bias[b, h, q_idx, torch.clamp(distance, 0, extent - 1)]
        return torch.where(distance < extent, score + relative, score)

    return score_mod


def inkling2_relative_flex_mask(batch_size: int, q_length: int, kv_length: int, **kwargs) -> torch.Tensor | None:
    """The 2D padding mask the kernel reads on a full-sequence forward, as a varlen flash kernel takes it (the documents
    come off ``position_ids``); the eager mask on a KV-cache decode step, which the eager attention runs."""
    mask = flash_attention_mask if q_length == kv_length else eager_mask
    return mask(batch_size=batch_size, q_length=q_length, kv_length=kv_length, **kwargs)


def inkling2_relative_flex_attention(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    sliding_window: int | None = None,
    position_bias: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    **kwargs,
) -> tuple[torch.Tensor, None]:
    """``query`` ``[B, H, Q, D]``, ``key``/``value`` ``[B, KV, Q, D]``, ``position_bias`` the compact
    ``[B, H, Q, rel_extent]`` logits, ``sinks`` ``[B, H, Q, 1]``, ``attention_mask`` the 2D padding mask or None.

    The ``score_mod`` adds the bias entry at each score's distance, none at or past ``rel_extent``, so no
    ``[q_len, kv_len]`` bias or score plane is built. The sink column, logit ``sink`` and value zero, takes the share
    ``exp(sink) / (exp(lse) + exp(sink))`` of the softmax mass, so the output is the sink-free attention scaled by
    ``sigmoid(lse - sink)``.

    A KV-cache decode step (fewer queries than keys) arrives with the eager mask and the dense relative bias, and runs
    the eager attention. So does the composite's vision tower, whose config carries the same implementation name and
    whose attention passes neither a relative bias nor sinks."""
    if position_bias is None and sinks is None:
        return inkling2_modeling.eager_attention_forward(
            module, query, key, value, attention_mask, scaling, dropout=dropout, **kwargs
        )
    batch, _, length, _ = query.shape
    if key.shape[2] != length:
        return inkling2_modeling.eager_attention_forward(
            module,
            query,
            key,
            value,
            attention_mask,
            scaling,
            dropout=dropout,
            position_bias=position_bias,
            sinks=sinks,
        )
    if dropout:
        raise ValueError(f"{INKLING2_RELATIVE_FLEX} takes no attention dropout, got {dropout}.")
    if position_bias is None or sinks is None:
        raise ValueError(
            f"{INKLING2_RELATIVE_FLEX} serves Inkling 2's text attention layers, which pass both a relative bias and "
            f"sinks; this call passes one of them."
        )
    extent = position_bias.shape[-1]
    if position_bias.shape != (batch, query.shape[1], length, extent):
        raise ValueError(
            f"{INKLING2_RELATIVE_FLEX} reads the compact [batch, heads, q_len, rel_extent] relative logits, got "
            f"{tuple(position_bias.shape)}: the relative-logits patch is not active on this layer."
        )
    if position_ids is None:
        position_ids = torch.arange(length, device=query.device).unsqueeze(0)
        setattr(position_ids, RESTARTS_ATTR, False)
    if attention_mask is not None and attention_mask.dim() != 2:
        raise ValueError(f"{INKLING2_RELATIVE_FLEX} takes a 2D padding mask, got shape {tuple(attention_mask.shape)}.")
    if uses_relative_flash(query, key, value, position_bias):
        if (
            sliding_window is None
            and _holds_one_document_per_row(position_ids, attention_mask)
            and uses_far_field_flash(query, position_bias)
        ):
            bounds = _row_bounds(position_ids, None, extent, batch, length)
            out = split_relative_flash_attention(
                query, key, value, position_bias, sinks.squeeze(-1), bounds, scaling, _attention_replay(module, query)
            )
            return out, None
        bounds = _row_bounds(position_ids, attention_mask, sliding_window, batch, length)
        out = relative_flash_attention(
            query,
            key,
            value,
            position_bias,
            sinks.squeeze(-1),
            bounds,
            scaling,
            banded=sliding_window is not None,
            replay=_attention_replay(module, query),
        )
        return out, None
    block_masks = _row_block_masks(position_ids, attention_mask, sliding_window, batch, length)
    padding = max(_MIN_ROW_LENGTH - length, 0)
    if padding:
        query, key, value = (torch.nn.functional.pad(t, (0, 0, 0, padding)) for t in (query, key, value))
        # Padded in the layout the relative-logits patch emits, a transposed [batch, q_len, heads, rel_extent].
        position_bias = torch.nn.functional.pad(position_bias.transpose(1, 2), (0, 0, 0, 0, 0, padding)).transpose(
            1, 2
        )
    else:
        # The compiled graph guards on strides, and the layers hand over transposed views and copies alike.
        query, key, value = query.contiguous(), key.contiguous(), value.contiguous()
    records_grad = torch.is_grad_enabled() and any(t.requires_grad for t in (query, key, value, position_bias))
    if records_grad:
        # A frozen input joins as a detached leaf, so the graph never depends on which projections train.
        query, key, value, position_bias = (
            t if t.requires_grad else t.detach().requires_grad_() for t in (query, key, value, position_bias)
        )
    outputs, normalizers = [], []
    with torch.set_grad_enabled(records_grad), torch.autocast(query.device.type, enabled=False):
        for row, block_mask in enumerate(block_masks):
            out, aux = _compiled_flex(
                query[row : row + 1],
                key[row : row + 1],
                value[row : row + 1],
                score_mod=_relative_score_mod(position_bias[row : row + 1]),
                block_mask=block_mask,
                scale=scaling,
                enable_gqa=key.shape[1] != query.shape[1],
                return_aux=AuxRequest(lse=True),
                kernel_options=None if query.dtype == torch.float32 else _KERNEL_OPTIONS,
            )
            outputs.append(out)
            normalizers.append(aux.lse)
    out = torch.cat(outputs)[:, :, :length]
    lse = torch.cat(normalizers)[:, :, :length]
    # A query with no key in reach has lse -inf, so a zero share: it attends to the sink alone, as on the eager path.
    sink_share = torch.sigmoid(lse - sinks.squeeze(-1).float())
    out = (out.float() * sink_share.unsqueeze(-1)).to(query.dtype)
    return out.transpose(1, 2).contiguous(), None


def register_inkling2_relative_flex() -> str:
    if INKLING2_RELATIVE_FLEX not in ALL_ATTENTION_FUNCTIONS:
        ALL_ATTENTION_FUNCTIONS.register(INKLING2_RELATIVE_FLEX, inkling2_relative_flex_attention)
        ALL_MASK_ATTENTION_FUNCTIONS.register(INKLING2_RELATIVE_FLEX, inkling2_relative_flex_mask)
        logger.info(
            f"Registered attention '{INKLING2_RELATIVE_FLEX}': Inkling 2's relative logits and sinks on the relative "
            "flash kernel, or on compiled block-sparse FlexAttention where it does not apply."
        )
    return INKLING2_RELATIVE_FLEX


def _warmup_calls(model: torch.nn.Module) -> set[_WarmupCall]:
    return {
        _WarmupCall(
            module.num_heads,
            module.num_key_value_heads,
            module.head_dim,
            module.rel_extent,
            module.scaling,
            module.sliding_window,
        )
        for module in model.modules()
        if isinstance(module, _ATTENTION_CLASSES) and module.config._attn_implementation == INKLING2_RELATIVE_FLEX
    }


def warm_inkling2_relative_flex_kernels(
    model: torch.nn.Module, *, dtype: torch.dtype, device: torch.device | None = None
) -> None:
    """Per attention signature of the model, compile the relative flash kernels where they serve the call, else the
    block-mask graph and the training and forward-only FlexAttention graphs, so no rank compiles one mid-run.
    Rank-local; the caller fences it."""
    calls = _warmup_calls(model)
    if not calls:
        return
    if device is None:
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
    flash_calls = far_field_calls = 0
    for call in sorted(calls, key=str):
        span = max(call.extent, _TILE)
        seq = 2 * span + 3  # past the relative extent (a sliding layer's window), off the tile edge
        two_documents = torch.cat([torch.arange(span), torch.arange(seq - span)]).to(device).unsqueeze(0)
        one_document = torch.arange(seq, device=device).unsqueeze(0)
        setattr(one_document, RESTARTS_ATTR, False)
        layouts = [two_documents] if call.window is not None else [two_documents, one_document]
        for position_ids, records_grad in itertools.product(layouts, (True, False)):
            # Laid out as the layers' projections emit them, which the kernels' specializations and the compiled
            # graph's guards key on.
            query, key, value, position_bias, sinks = (
                torch.zeros(1, seq, heads, width, device=device, dtype=dtype, requires_grad=records_grad).transpose(
                    1, 2
                )
                for heads, width in (
                    (call.heads, call.head_dim),
                    (call.kv_heads, call.head_dim),
                    (call.kv_heads, call.head_dim),
                    (call.heads, call.extent),
                    (call.heads, 1),
                )
            )
            if records_grad and uses_relative_flash(query, key, value, position_bias):
                if position_ids is one_document and uses_far_field_flash(query, position_bias):
                    far_field_calls += 1
                elif position_ids is two_documents:
                    flash_calls += 1
            out, _ = inkling2_relative_flex_attention(
                None,
                query,
                key,
                value,
                None,
                call.scaling,
                sliding_window=call.window,
                position_bias=position_bias,
                sinks=sinks,
                position_ids=position_ids,
            )
            if records_grad:
                out.sum().backward()
    logger.info(
        f"Compiled the {INKLING2_RELATIVE_FLEX} kernels of {len(calls)} call(s), training and forward-only: "
        f"{flash_calls} on the relative flash kernel ({far_field_calls} with a far field on FA4), "
        f"{len(calls) - flash_calls} on FlexAttention"
    )

"""``eager_gqa``: gpt-oss's eager attention with its sinks, computed per key/value head group instead of on keys and
values repeated out to every query head. The math and dtypes are eager's; it only skips ``repeat_kv``, whose copy of
the cache dominates a decode step at large batch (64 query heads over 8 key/value heads).
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional
from transformers import AttentionInterface
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, eager_mask

NAME = "eager_gqa"


def eager_gqa_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    s_aux: torch.Tensor | None = None,
    **kwargs: object,
) -> tuple[torch.Tensor, None]:
    """Attention over ``query [B, H, Lq, D]`` and ``key``/``value [B, Hkv, Lk, D]``, query head ``h`` reading key
    head ``h // (H / Hkv)`` as ``repeat_kv`` lays them out; returns ``[B, Lq, H, D]`` and no weights. Raises without
    sinks, which a gpt-oss layer always passes."""
    if s_aux is None:
        raise ValueError(f"{NAME} carries gpt-oss attention sinks; this layer passed none (s_aux)")
    batch, heads, query_length, head_dim = query.shape
    kv_heads = key.shape[1]
    group = heads // kv_heads
    grouped = query.reshape(batch, kv_heads, group * query_length, head_dim)
    scores = torch.matmul(grouped, key.transpose(2, 3)) * scaling
    scores = scores.view(batch, kv_heads, group, query_length, -1)
    if attention_mask is not None:
        scores = scores + attention_mask[:, :, None, :, : key.shape[-2]]
    sinks = s_aux.reshape(1, kv_heads, group, 1, 1).expand(batch, -1, -1, query_length, -1).to(scores.dtype)
    combined = torch.cat([scores, sinks], dim=-1)
    combined = combined - combined.max(dim=-1, keepdim=True).values
    probs = functional.softmax(combined, dim=-1, dtype=combined.dtype)[..., :-1]
    probs = functional.dropout(probs, p=dropout, training=module.training).to(value.dtype)
    output = torch.matmul(probs.reshape(batch, kv_heads, group * query_length, -1), value)
    return output.view(batch, heads, query_length, head_dim).transpose(1, 2).contiguous(), None


def register_eager_gqa() -> str:
    """Register ``eager_gqa`` with transformers' attention and mask interfaces (eager's mask); returns its name."""
    AttentionInterface.register(NAME, eager_gqa_attention_forward)
    ALL_MASK_ATTENTION_FUNCTIONS.register(NAME, eager_mask)
    return NAME

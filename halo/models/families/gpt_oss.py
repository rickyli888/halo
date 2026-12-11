from __future__ import annotations

import functools

import torch
from transformers import modeling_flash_attention_utils as flash_utils
from transformers.models.gpt_oss.modeling_gpt_oss import GptOssModel

from halo.models.introspection.module_tree import CAPTURABLE_BACKBONE_ATTR

_PROBE_ATTR = "_halo_capture_safe_probe"


def _capture_safe_packed_probe(probe):
    last = None

    @functools.wraps(probe)
    def packed(position_ids, batch_size):
        nonlocal last
        if not torch.cuda.is_current_stream_capturing():
            last = bool(probe(position_ids, batch_size))
        return last

    setattr(packed, _PROBE_ATTR, True)
    return packed


def apply_gpt_oss_patches() -> None:
    setattr(GptOssModel, CAPTURABLE_BACKBONE_ATTR, True)
    if not getattr(flash_utils._is_packed_sequence, _PROBE_ATTR, False):
        flash_utils._is_packed_sequence = _capture_safe_packed_probe(flash_utils._is_packed_sequence)

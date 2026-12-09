#!/usr/bin/env python
"""The SFT trainer's CUDA-graph replay reaches only a backbone whose class declares itself capturable."""

import pytest

from halo.models.families.inkling2 import apply_inkling2_patches
from halo.models.introspection.module_tree import hidden_state_backbone
from halo.trainers.forward_graphs import ForwardGraphs, install_forward_graphs
from tests.common.tiny_models import (
    TINY_DENSE_FAMILIES,
    TINY_MOE_FAMILIES,
    TINY_MOE_VLM_FAMILIES,
    tiny_family_model,
)

_FAMILIES = TINY_DENSE_FAMILIES | TINY_MOE_FAMILIES | TINY_MOE_VLM_FAMILIES


@pytest.mark.parametrize("family", ["inkling2_text", "inkling2_loop_text", "inkling2", "inkling2_loop"])
def test_an_inkling2_backbone_replays_from_graphs(family):
    apply_inkling2_patches()
    model = tiny_family_model(_FAMILIES[family])
    install_forward_graphs(model)
    install_forward_graphs(model)
    forward = hidden_state_backbone(model).forward
    assert isinstance(forward, ForwardGraphs)
    assert not isinstance(forward._eager, ForwardGraphs)


@pytest.mark.parametrize("family", ["qwen3", "qwen3_5", "deepseek_v4"])
def test_any_other_backbone_keeps_its_forward(family):
    apply_inkling2_patches()
    model = tiny_family_model(_FAMILIES[family])
    install_forward_graphs(model)
    assert "forward" not in vars(hidden_state_backbone(model))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

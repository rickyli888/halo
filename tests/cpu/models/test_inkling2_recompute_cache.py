#!/usr/bin/env python
"""The recompute cache's seams: ``replay_slot`` hands a training checkpoint's first pass a slot where the device keeps
the reserve free and its recompute the slot that pass filled, and nothing elsewhere; a replayed grouped GEMM returns
the kept product without running the GEMM and takes the same gradient bit for bit; Inkling 2's EP layer asks for a slot
only inside its routed compute and only for a frozen bf16 weight; a decoder layer runs without its checkpoint only once
it has learned what a call of its length keeps and that fits, keeps each call's decision, and takes the checkpointed
run's gradients."""

from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.distributed.expert_parallel.families import inkling2 as ep_inkling2
from halo.distributed.expert_parallel.families.inkling2 import EPInkling2MoELayer
from halo.distributed.expert_parallel.moe_layer.compute import EPExpertComputeMixin
from halo.kernels.grouped_mm import grouped_mm
from halo.models import gradient_checkpointing
from halo.models.attention.inkling2_relative_flex import inkling2_backward_reserve
from halo.models.families import inkling2 as families_inkling2
from halo.models.families.inkling2 import apply_inkling2_patches
from halo.models.gradient_checkpointing import RecomputeScope, replay_slot
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, excite_messages
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

CUDA = torch.device("cuda", 0)
TOTAL = 100


class _Owner:
    """Slots are keyed by identity."""


@pytest.fixture
def allocated():
    """A CUDA device of ``TOTAL`` bytes whose allocated count the test sets."""
    used = [0]
    properties = mock.Mock(total_memory=TOTAL)
    with (
        mock.patch.object(gradient_checkpointing.torch.cuda, "get_device_properties", return_value=properties),
        mock.patch.object(gradient_checkpointing.torch.cuda, "memory_allocated", side_effect=lambda _: used[0]),
    ):
        yield used


def test_no_slot_outside_a_training_checkpoint(allocated):
    owner = _Owner()
    assert replay_slot(owner, "out", 1, CUDA, 0) is None
    with torch.no_grad():
        frozen = RecomputeScope()
    with frozen:
        assert replay_slot(owner, "out", 1, CUDA, 0) is None
    with RecomputeScope():
        assert replay_slot(owner, "out", 1, torch.device("cpu"), 0) is None


def test_the_recompute_reads_the_slot_its_first_pass_filled(allocated):
    owner, scope = _Owner(), RecomputeScope()
    allocated[0] = 50
    with scope:
        first = replay_slot(owner, "out", 10, CUDA, 0)
        second = replay_slot(owner, "out", 10, CUDA, 0)
        assert first == {} and second == {} and first is not second
        first["out"] = "kept"
    with scope:
        assert replay_slot(owner, "out", 10, CUDA, 0) == {"out": "kept"}
        assert replay_slot(owner, "out", 10, CUDA, 0) is None, "an unfilled slot replays nothing"


def test_a_result_past_the_reserve_is_computed_in_both_passes(allocated):
    owner, scope = _Owner(), RecomputeScope()
    allocated[0] = 55
    with scope:
        assert replay_slot(owner, "out", 6, CUDA, 35) is None
        replay_slot(owner, "out", 5, CUDA, 35)["out"] = "kept"
    with scope:
        assert replay_slot(owner, "out", 6, CUDA, 35) is None
        assert replay_slot(owner, "out", 5, CUDA, 35) == {"out": "kept"}


def _operands():
    generator = torch.Generator().manual_seed(0)
    tokens = torch.randn(6, 16, generator=generator, dtype=torch.bfloat16)
    weight = torch.randn(2, 16, 8, generator=generator, dtype=torch.bfloat16)
    return tokens, weight, torch.tensor([3, 6], dtype=torch.int32)


def test_a_replayed_grouped_gemm_runs_no_gemm_and_matches_bitwise():
    tokens, weight, offs = _operands()
    replay = {}
    with torch.no_grad():
        kept = grouped_mm(tokens, weight, offs=offs, replay=replay)
    assert replay["out"] is kept

    leaf = tokens.clone().requires_grad_()
    probe = torch.linspace(-1, 1, kept.numel()).view_as(kept)
    (grouped_mm(leaf, weight, offs=offs).float() * probe).sum().backward()
    replayed = tokens.clone().requires_grad_()
    with mock.patch.object(F, "grouped_mm", wraps=F.grouped_mm) as gemm:
        out = grouped_mm(replayed, weight, offs=offs, replay=replay)
        assert gemm.call_count == 0
        (out.float() * probe).sum().backward()
    assert torch.equal(out.detach(), kept)
    assert torch.equal(replayed.grad, leaf.grad)


def _layer(trained: bool) -> EPInkling2MoELayer:
    layer = EPInkling2MoELayer.__new__(EPInkling2MoELayer)
    nn.Module.__init__(layer)
    layer.gate_up_proj = nn.Parameter(_operands()[1], requires_grad=trained)
    layer._lowp, layer._lowp_weight_cacheable, layer.hidden_dim = None, True, 8
    layer._expert_lora_attrs = frozenset()
    layer._frozen_formats = {}
    return layer


@pytest.mark.parametrize(
    ("inside", "trained", "asks"), [(True, False, True), (False, False, False), (True, True, False)]
)
def test_the_ep_layer_asks_for_a_slot_only_in_its_routed_compute_for_a_frozen_weight(inside, trained, asks):
    """The kernel warm-up's GEMMs run in the first pass only, so a slot taken there would shift the recompute's."""
    layer = _layer(trained)
    layer._replay_reserve = 0 if inside else None
    tokens, _, offs = _operands()
    with mock.patch.object(ep_inkling2, "replay_slot", return_value=None) as slot:
        out = layer._expert_base_proj(tokens, "gate_up_proj", offs, torch.bfloat16)
    assert slot.called == asks
    if asks:
        assert slot.call_args.args[:4] == (layer, "gate_up_proj", 6 * 8 * 2, tokens.device)
    assert torch.equal(out.detach(), F.grouped_mm(tokens, layer.gate_up_proj.detach(), offs=offs))


def test_the_routed_compute_clears_the_flag_after_a_raise():
    layer = _layer(False)
    with mock.patch.object(EPExpertComputeMixin, "_compute_experts_grouped", side_effect=RuntimeError):
        with pytest.raises(RuntimeError):
            layer._compute_experts_grouped(torch.zeros(4, 8), None, None, torch.bfloat16, recv_counts=None)
    assert layer._replay_reserve is None


def test_a_layer_runs_unchecked_only_once_its_length_is_learned_and_fits():
    layer = nn.Module()
    hidden = SimpleNamespace(shape=torch.Size([2, 3, 8]), device=CUDA)
    with mock.patch.object(families_inkling2, "fits_device_memory", return_value=True) as fits:
        assert not families_inkling2._runs_unchecked(layer, (hidden,), None)
        layer.__dict__[families_inkling2._UNCHECKED_BYTES_ATTR] = {6: 1000, 7: 1}
        assert families_inkling2._runs_unchecked(layer, (hidden,), None)
    reserve = families_inkling2._UNCHECKED_RESERVE_SHARE * inkling2_backward_reserve(6, 8)
    assert fits.call_args.args == (CUDA, 1000 + int(reserve))


def test_a_planned_call_keeps_its_decision_and_each_pass_of_a_forward_takes_its_own():
    """A CUDA graph replays the calls its capture ran, so a later step's free memory changes no decision."""
    layer = nn.Module()
    layer.__dict__[families_inkling2._UNCHECKED_BYTES_ATTR] = {6: 1000}
    hidden = SimpleNamespace(shape=torch.Size([2, 3, 8]), device=CUDA)

    def forward(passes: int) -> list[bool]:
        position_ids = torch.arange(3)[None]
        return [families_inkling2._runs_unchecked(layer, (hidden,), position_ids) for _ in range(passes)]

    with mock.patch.object(families_inkling2, "fits_device_memory", side_effect=[True, False]) as fits:
        assert forward(2) == [True, False]
        assert forward(2) == [True, False]
    assert fits.call_count == 2
    with mock.patch.object(families_inkling2, "fits_device_memory", return_value=True):
        assert forward(3) == [True, False, True]


def _tiny_mini():
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"])
    excite_messages(model)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    return model.train()


def _gradients(unchecked: bool) -> dict[str, torch.Tensor]:
    model = _tiny_mini()
    input_ids = torch.randint(
        0, TINY_INKLING2_LOOP_TEXT["vocab_size"], (1, 24), generator=torch.Generator().manual_seed(1)
    )
    layers = [module for module in model.modules() if isinstance(module, GradientCheckpointingLayer)]
    checkpoints = mock.Mock(
        side_effect=lambda function, *args: torch.utils.checkpoint.checkpoint(function, *args, use_reentrant=True)
    )
    for layer in layers:
        layer._gradient_checkpointing_func = checkpoints
    with mock.patch.object(families_inkling2, "_runs_unchecked", return_value=unchecked):
        model(input_ids=input_ids, labels=input_ids).loss.backward()
    assert all(layer.gradient_checkpointing for layer in layers), "a call left its layer's checkpointing off"
    return checkpoints.call_count, {name: p.grad for name, p in model.named_parameters() if p.grad is not None}


def test_an_unchecked_call_takes_the_checkpointed_gradients():
    apply_inkling2_patches()
    checkpoints, want = _gradients(False)
    unchecked, got = _gradients(True)
    assert checkpoints > 0 and unchecked == 0
    assert got.keys() == want.keys()
    for name in want:
        # fp32 rounding: a parameter several calls use sums their gradients in another order.
        gap = (got[name] - want[name]).abs().max() / want[name].abs().max()
        assert gap <= 1e-5, f"{name}: {gap.item():.2e} of its largest gradient"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

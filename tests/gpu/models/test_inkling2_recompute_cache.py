#!/usr/bin/env python
"""The tiny Inkling-2-Mini on the relative flash kernel and grouped experts at EP1, its experts frozen, under reentrant
gradient checkpointing, two steps: with ``HALO_INKLING2_RECOMPUTE_CACHE`` the first step's recompute runs no attention
forward kernel and only the backward's expert GEMMs, its loss and gradients equal the run without it bit for bit, and
the second step, which has learned what each call keeps, runs every layer without its checkpoint, with the same loss
and, in fp32, gradients within rounding; with no device memory to spare it keeps nothing, recomputes everything and
matches bit for bit."""

import contextlib
import os
from collections import Counter
from unittest import mock

import torch
import torch.nn.functional as F

from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.kernels import relative_flash_attention as flash
from halo.models import gradient_checkpointing
from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX, register_inkling2_relative_flex
from halo.models.families import inkling2 as families_inkling2
from halo.models.families.inkling2 import apply_inkling2_patches
from halo.models.gradient_checkpointing import install_recompute_scopes
from halo.models.moe.config_fields import require_expert_count
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, excite_messages
from tests.common.parallelism import single_process_ep_config
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

DEV = "cuda"
KNOB = "HALO_INKLING2_RECOMPUTE_CACHE"
# Two rows past the tiny config's 16-token window and relative extent, over several flash tiles.
BATCH, LENGTH = 2, 300


def _model(dtype: torch.dtype):
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"])
    excite_messages(model)
    model = model.to(DEV, dtype)
    model.config._attn_implementation = INKLING2_RELATIVE_FLEX
    apply_ep_layers(model, single_process_ep_config(require_expert_count(model.config), use_grouped_gemm=True))
    for _, layer in named_ep_layers(model):
        for _, parameter in layer.expert_named_params():
            parameter.requires_grad_(False)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    install_recompute_scopes(model)
    return model.train()


def _step(model, input_ids) -> tuple[torch.Tensor, dict[str, torch.Tensor], Counter]:
    """The loss and gradients of one step, and the attention forward kernels, expert GEMMs and checkpoints it ran."""
    launches = Counter()
    phase = ["forward"]
    attention_forward, gemm = flash._forward, F.grouped_mm

    def count(name, fn):
        def counted(*args, **kwargs):
            launches[f"{phase[0]} {name}"] += 1
            return fn(*args, **kwargs)

        return counted

    model.zero_grad(set_to_none=True)
    checkpointed = [layer for layer in model.modules() if getattr(layer, "_gradient_checkpointing_func", None)]
    with (
        mock.patch.object(flash, "_forward", count("attention", attention_forward)),
        mock.patch.object(F, "grouped_mm", count("gemm", gemm)),
        contextlib.ExitStack() as stack,
    ):
        for layer in checkpointed:
            stack.enter_context(
                mock.patch.object(
                    layer, "_gradient_checkpointing_func", count("checkpoint", layer._gradient_checkpointing_func)
                )
            )
        loss = model(input_ids=input_ids, labels=input_ids, use_cache=False).loss
        phase[0] = "backward"
        loss.backward()
    grads = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
    return loss.detach(), grads, launches


def _two_steps(knob: str, dtype: torch.dtype = torch.bfloat16) -> list[tuple]:
    os.environ[KNOB] = knob
    model = _model(dtype)
    input_ids = torch.randint(
        0,
        TINY_INKLING2_LOOP_TEXT["vocab_size"],
        (BATCH, LENGTH),
        device=DEV,
        generator=torch.Generator(DEV).manual_seed(1),
    )
    steps = [_step(model, input_ids) for _ in range(2)]
    os.environ.pop(KNOB)
    return steps


def _assert_bitwise(label: str, want: tuple, got: tuple) -> None:
    assert torch.equal(got[0], want[0]), f"{label}: loss {got[0].item()} against {want[0].item()}"
    assert got[1].keys() == want[1].keys(), f"{label}: other parameters took a gradient"
    differing = [name for name in want[1] if not torch.equal(got[1][name], want[1][name])]
    assert not differing, f"{label}: {len(differing)} gradients differ, first {differing[:3]}"


def check_cache_skips_the_recompute() -> None:
    reference, cached = _two_steps("0"), _two_steps("1")
    for index in range(2):
        log(
            f"  step {index + 1} launches without the cache {dict(reference[index][2])}, with it {dict(cached[index][2])}"
        )
    first, want = cached[0][2], reference[0][2]
    assert want["backward attention"] > 0, "premise: the recompute runs the attention forward kernel"
    assert first["backward attention"] == 0, "the recompute ran an attention forward kernel"
    assert first["backward gemm"] * 2 == want["backward gemm"], "the recompute ran an expert GEMM"
    assert any(".self_attn." in name for name in reference[0][1])
    _assert_bitwise("first step", reference[0], cached[0])

    second = cached[1][2]
    assert second["forward checkpoint"] == 0, f"{second['forward checkpoint']} calls checkpointed with room to spare"
    assert second["backward attention"] == 0 and second["backward gemm"] == first["backward gemm"]
    assert torch.equal(cached[1][0], reference[1][0]), "the unchecked step's loss differs"


def check_unchecked_step_matches_in_fp32() -> None:
    """In fp32, where reordered sums differ by about 1e-6: in bf16 they differ by about 2e-2, while the checkpointed
    run's own bf16 gradients sit about 0.3 from these fp32 ones."""
    reference, cached = _two_steps("0", torch.float32), _two_steps("1", torch.float32)
    assert cached[1][2]["forward checkpoint"] == 0, "premise: the second step runs every layer without its checkpoint"
    assert torch.equal(cached[1][0], reference[1][0]), "the unchecked step's loss differs"
    assert cached[1][1].keys() == reference[1][1].keys(), "other parameters took a gradient"
    gaps = {
        name: ((cached[1][1][name] - want).abs().max() / want.abs().max()).item()
        for name, want in reference[1][1].items()
    }
    worst = max(gaps, key=gaps.get)
    log(f"  unchecked fp32 step: largest gradient gap {gaps[worst]:.2e} of its largest value, {worst}")
    assert gaps[worst] <= 1e-5, f"{worst}: {gaps[worst]:.2e} of its largest gradient"


def check_no_room_keeps_nothing_bitwise() -> None:
    reference = _two_steps("0")
    with (
        mock.patch.object(gradient_checkpointing, "fits_device_memory", return_value=False),
        mock.patch.object(families_inkling2, "fits_device_memory", return_value=False),
    ):
        capped = _two_steps("1")
    for want, got in zip(reference, capped, strict=True):
        assert got[2] == want[2], f"launches {dict(got[2])} against {dict(want[2])}"
        _assert_bitwise("no room", want, got)


@gpu_test_main(exact_world_size=1, prefix="inkling2_recompute_cache", partial_state=False)
def run(ctx) -> dict:
    apply_inkling2_patches()
    register_inkling2_relative_flex()
    checks: dict[str, bool] = {}
    record_check(checks, "cache_skips_the_recompute", check_cache_skips_the_recompute)
    record_check(checks, "unchecked_step_matches_in_fp32", check_unchecked_step_matches_in_fp32)
    record_check(checks, "no_room_keeps_nothing_bitwise", check_no_room_keeps_nothing_bitwise)
    return {"checks": checks}


if __name__ == "__main__":
    run()

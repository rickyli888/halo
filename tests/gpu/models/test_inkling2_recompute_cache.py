#!/usr/bin/env python
"""The tiny Inkling-2-Mini in bf16 on the relative flash kernel and grouped experts at EP1, its experts frozen, under
reentrant gradient checkpointing: with ``HALO_INKLING2_RECOMPUTE_CACHE`` the recompute runs no attention forward
kernel and half the expert GEMMs (the backward's own), and the loss and every gradient equal the run without it bit
for bit; with the memory ceilings at zero it keeps nothing, runs them all again, and still matches bit for bit."""

import os
from collections import Counter
from unittest import mock

import torch
import torch.nn.functional as F

from halo.distributed.expert_parallel.families.inkling2 import EPInkling2MoELayer
from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.kernels import relative_flash_attention as flash
from halo.models.attention import inkling2_relative_flex
from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX, register_inkling2_relative_flex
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


def _model():
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"])
    excite_messages(model)
    model = model.to(DEV, torch.bfloat16)
    model.config._attn_implementation = INKLING2_RELATIVE_FLEX
    apply_ep_layers(model, single_process_ep_config(require_expert_count(model.config), use_grouped_gemm=True))
    for _, layer in named_ep_layers(model):
        for _, parameter in layer.expert_named_params():
            parameter.requires_grad_(False)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    install_recompute_scopes(model)
    return model.train()


def _step(knob: str) -> tuple[torch.Tensor, dict[str, torch.Tensor], Counter]:
    """A fresh model's loss and gradients, and the attention forward kernels and grouped GEMMs each phase ran."""
    os.environ[KNOB] = knob
    model = _model()
    input_ids = torch.randint(
        0,
        TINY_INKLING2_LOOP_TEXT["vocab_size"],
        (BATCH, LENGTH),
        device=DEV,
        generator=torch.Generator(DEV).manual_seed(1),
    )
    launches = Counter()
    phase = ["forward"]
    attention_forward, gemm = flash._forward, F.grouped_mm

    def count_attention(*args, **kwargs):
        launches[f"{phase[0]} attention"] += 1
        return attention_forward(*args, **kwargs)

    def count_gemm(*args, **kwargs):
        launches[f"{phase[0]} gemm"] += 1
        return gemm(*args, **kwargs)

    with mock.patch.object(flash, "_forward", count_attention), mock.patch.object(F, "grouped_mm", count_gemm):
        loss = model(input_ids=input_ids, labels=input_ids, use_cache=False).loss
        phase[0] = "backward"
        loss.backward()
    os.environ.pop(KNOB)
    grads = {name: p.grad for name, p in model.named_parameters() if p.grad is not None}
    return loss.detach(), grads, launches


def _assert_bitwise(label: str, want: tuple, got: tuple) -> None:
    assert torch.equal(got[0], want[0]), f"{label}: loss {got[0].item()} against {want[0].item()}"
    assert got[1].keys() == want[1].keys(), f"{label}: other parameters took a gradient"
    differing = [name for name in want[1] if not torch.equal(got[1][name], want[1][name])]
    assert not differing, f"{label}: {len(differing)} gradients differ, first {differing[:3]}"


def check_cache_skips_the_recompute_bitwise() -> None:
    reference, cached = _step("0"), _step("1")
    log(f"  launches without the cache {dict(reference[2])}, with it {dict(cached[2])}")
    assert reference[2]["backward attention"] > 0, "premise: the recompute runs the attention forward kernel"
    assert cached[2]["backward attention"] == 0, "the recompute ran an attention forward kernel"
    assert cached[2]["backward gemm"] * 2 == reference[2]["backward gemm"], "the recompute ran an expert GEMM"
    assert cached[2]["forward attention"] == reference[2]["forward attention"]
    assert len(reference[1]) > 0 and any(".self_attn." in name for name in reference[1])
    _assert_bitwise("cache", reference, cached)


def check_zero_ceilings_keep_nothing_bitwise() -> None:
    reference = _step("0")
    with (
        mock.patch.object(inkling2_relative_flex, "_ATTENTION_REPLAY_CEILING", 0.0),
        mock.patch.dict(EPInkling2MoELayer._REPLAY_CEILINGS, {"gate_up_proj": 0.0, "down_proj": 0.0}),
    ):
        capped = _step("1")
    assert capped[2] == reference[2], f"launches {dict(capped[2])} against {dict(reference[2])}"
    _assert_bitwise("zero ceilings", reference, capped)


@gpu_test_main(exact_world_size=1, prefix="inkling2_recompute_cache", partial_state=False)
def run(ctx) -> dict:
    apply_inkling2_patches()
    register_inkling2_relative_flex()
    checks: dict[str, bool] = {}
    record_check(checks, "cache_skips_the_recompute_bitwise", check_cache_skips_the_recompute_bitwise)
    record_check(checks, "zero_ceilings_keep_nothing_bitwise", check_zero_ceilings_keep_nothing_bitwise)
    return {"checks": checks}


if __name__ == "__main__":
    run()

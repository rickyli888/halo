#!/usr/bin/env python
from unittest.mock import patch

import torch

from halo.distributed.expert_parallel.families import gpt_oss
from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.distributed.parallelism_config import ParallelismConfig
from halo.kernels.fused_glu import GluCombine
from halo.kernels.gpt_oss_experts import BiasedPackedGLU, BiasedWeightedUnpermute
from halo.kernels.moe_permute import MoEWeightedUnpermute, build_inv_map
from tests.common.harness import gpu_test_main
from tests.common.numerics import fro_rel_err
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

EXPERTS, WIDTH, ROWS, TOP_K = 32, 2880, 1027, 4
COMBINE = GluCombine.gptoss(1.702, 7.0)
LAYER_REL_ERR = 2e-2


def _leaf(shape, generator, scale=1.0):
    drawn = torch.randn(shape, device="cuda", generator=generator) * scale
    return drawn.bfloat16().requires_grad_()


def _outputs_and_grads(call, *leaves):
    out = call(*leaves)
    seed = torch.Generator(device="cuda").manual_seed(1)
    grad = torch.randn(out.shape, device="cuda", generator=seed).bfloat16()
    return [out.detach(), *torch.autograd.grad(out, leaves, grad)]


def _bit_identical(left, right) -> bool:
    return all(torch.equal(a, b) for a, b in zip(left, right, strict=True))


def _glu_matches(generator) -> bool:
    gate_up = _leaf((ROWS, 2 * WIDTH), generator, scale=4.0)
    bias = _leaf((EXPERTS, 2 * WIDTH), generator, scale=2.0).detach()
    ids = torch.randint(0, EXPERTS, (ROWS,), device="cuda", generator=generator).sort().values
    ours = _outputs_and_grads(lambda rows: BiasedPackedGLU.apply(rows, bias, ids, COMBINE), gate_up)
    return _bit_identical(ours, _outputs_and_grads(lambda rows: COMBINE.packed(rows + bias[ids]), gate_up))


def _unpermute_matches(generator) -> bool:
    token_idx = torch.arange(ROWS, device="cuda").repeat_interleave(TOP_K)
    token_idx = token_idx[torch.randperm(ROWS * TOP_K, device="cuda", generator=generator)]
    inv_map = build_inv_map(token_idx, ROWS, TOP_K)
    expert_out, weights = _leaf((ROWS * TOP_K, WIDTH), generator), _leaf((ROWS * TOP_K,), generator)
    bias = _leaf((EXPERTS, WIDTH), generator).detach()
    ids = torch.randint(0, EXPERTS, (ROWS * TOP_K,), device="cuda", generator=generator).sort().values
    ours = _outputs_and_grads(
        lambda out, w: BiasedWeightedUnpermute.apply(out, w, bias, ids, token_idx, inv_map), expert_out, weights
    )
    theirs = _outputs_and_grads(
        lambda out, w: MoEWeightedUnpermute.apply(out + bias[ids], w, token_idx, inv_map), expert_out, weights
    )
    return _bit_identical(ours, theirs)


def _frozen_layer():
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["gpt_oss"]).to("cuda", torch.bfloat16)
    for name, param in model.named_parameters():
        if "experts" in name and "bias" in name:
            torch.nn.init.normal_(param, std=0.5)
    apply_ep_layers(model, ParallelismConfig(ep_size=1).ep_config())
    model.requires_grad_(False)
    return named_ep_layers(model)[0][1]


def run(ctx) -> dict:
    generator = torch.Generator(device="cuda").manual_seed(0)
    layer = _frozen_layer()
    tokens = _leaf((2, 256, 256), generator)
    exported = layer.gather_expert_state_dict(device="cuda")
    with patch.object(gpt_oss.EPGptOssMoELayer, "_runs_frozen_experts", lambda *_: False):
        reference = _outputs_and_grads(lambda hidden: layer(hidden)[0], tokens)
    with patch.object(gpt_oss.BiasedPackedGLU, "apply", wraps=gpt_oss.BiasedPackedGLU.apply) as biased_glu:
        ours = _outputs_and_grads(lambda hidden: layer(hidden)[0], tokens)
        frozen_calls = biased_glu.call_count
        layer.down_proj.requires_grad_(True)
        _outputs_and_grads(lambda hidden: layer(hidden)[0], tokens)
        trained_calls = biased_glu.call_count - frozen_calls
    errors = [fro_rel_err(a, b) for a, b in zip(ours, reference, strict=True)]
    repacked = layer.gather_expert_state_dict(device="cuda")
    checks = {
        "glu_is_bit_identical": _glu_matches(generator),
        "unpermute_is_bit_identical": _unpermute_matches(generator),
        "layer_output_and_input_grad": max(errors) < LAYER_REL_ERR,
        "frozen_experts_take_the_kernels": frozen_calls == 1,
        "a_trained_expert_does_not": trained_calls == 0,
        "export_is_unchanged": exported.keys() == repacked.keys()
        and all(torch.equal(exported[key], repacked[key]) for key in exported),
    }
    return {"checks": checks, "metrics": {"layer_rel_fro": max(errors)}}


main = gpu_test_main(exact_world_size=1, prefix="gpt_oss_experts", partial_state=False)(run)

if __name__ == "__main__":
    main()

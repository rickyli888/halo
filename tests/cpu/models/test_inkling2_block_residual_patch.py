"""Inkling 2's block attention residual patch: upstream's residual's outputs and input gradients under the eager
attention, from one block state to the full stack and for one and three queries, as plain matmuls off CUDA; the
unweighted norm on torch's fused kernel; ``apply_inkling2_patches`` installs both."""

from types import SimpleNamespace

import pytest
import torch
from transformers.models.inkling2.modeling_inkling2 import Inkling2BlockAttentionResidual, Inkling2UnweightedRMSNorm

from halo.models.families.inkling2 import (
    UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD,
    UPSTREAM_UNWEIGHTED_RMS_NORM_FORWARD,
    _block_attention_residual_forward,
    _unweighted_rms_norm_forward,
    apply_inkling2_patches,
)

HIDDEN = 64
# Inkling-2-Small's 48 layers in blocks of 6: the final residual reads all eight finished blocks.
BLOCK_COUNTS = (0, 1, 8)


def _scored(forward, module, block_states, partial):
    block_states.grad = partial.grad = None
    outputs = torch.stack(forward(module, block_states, partial))
    weights = torch.linspace(-1.0, 1.0, HIDDEN)
    (outputs * weights).sum().backward()
    return outputs.detach(), block_states.grad.clone(), partial.grad.clone()


@pytest.mark.parametrize("num_queries", [1, 3])
@pytest.mark.parametrize("blocks", BLOCK_COUNTS)
def test_the_patch_is_the_upstream_residual(num_queries, blocks):
    torch.manual_seed(0)
    config = SimpleNamespace(hidden_size=HIDDEN, _attn_implementation="eager")
    module = Inkling2BlockAttentionResidual(config, num_queries=num_queries)
    torch.nn.init.normal_(module.query, std=1.0)
    block_states = torch.randn(2, 7, blocks, HIDDEN, requires_grad=True)
    partial = torch.randn(2, 7, HIDDEN, requires_grad=True)
    expected = _scored(UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD, module, block_states, partial)
    actual = _scored(_block_attention_residual_forward, module, block_states, partial)
    assert actual[0].shape == (num_queries, 2, 7, HIDDEN)
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_the_unweighted_norm_is_upstreams(dtype):
    """Both normalize in fp32 and round once to the input dtype; the input gradient arrives in that dtype too. The
    inputs sit at the epsilon's scale, so a dropped or moved epsilon shows."""
    torch.manual_seed(0)
    norm = Inkling2UnweightedRMSNorm(eps=1e-6)
    x = (1e-3 * torch.randn(2, 7, HIDDEN)).to(dtype)
    probe = torch.linspace(-1.0, 1.0, HIDDEN)
    results = []
    for forward in (UPSTREAM_UNWEIGHTED_RMS_NORM_FORWARD, _unweighted_rms_norm_forward):
        leaf = x.clone().requires_grad_()
        out = forward(norm, leaf)
        (out.float() * probe).sum().backward()
        results.append((out.detach(), leaf.grad))
    for got, want in zip(*results, strict=True):
        assert got.dtype == want.dtype == dtype
        torch.testing.assert_close(got, want)


@pytest.mark.parametrize(("dtype", "knob"), [(torch.float64, "1"), (torch.float32, "0")], ids=["fp64", "knob_off"])
def test_the_unweighted_norm_runs_upstreams_forward_off_its_dtypes_or_knob(monkeypatch, dtype, knob):
    """Upstream normalizes fp64 in fp32, which torch's kernel would not."""

    def refuse(*args, **kwargs):
        raise AssertionError("the fused norm ran")

    monkeypatch.setenv("HALO_INKLING2_KERNELS", knob)
    monkeypatch.setattr(torch.nn.functional, "rms_norm", refuse)
    norm = Inkling2UnweightedRMSNorm(eps=1e-6)
    x = torch.randn(2, 7, HIDDEN, dtype=dtype)
    assert torch.equal(_unweighted_rms_norm_forward(norm, x), UPSTREAM_UNWEIGHTED_RMS_NORM_FORWARD(norm, x))


def test_apply_installs_the_residual_and_norm_patches():
    apply_inkling2_patches()
    assert Inkling2BlockAttentionResidual.forward is _block_attention_residual_forward
    assert Inkling2UnweightedRMSNorm.forward is _unweighted_rms_norm_forward


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

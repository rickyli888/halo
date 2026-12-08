#!/usr/bin/env python
"""Inkling 2's attention-residual kernels (``halo/kernels/attention_residual.py``) against the family's matmul form,
outputs and the gradients of the block states, the partial state and the queries, under Triton's interpreter in a
fresh process."""

import pytest

from tests.common.repo import probe_findings

_MARKER = "ATTENTION_RESIDUAL_MISMATCHES:"
_PROBE = """
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from halo.kernels.attention_residual import attention_residual


def matmuls(block_states, partial, queries, eps):
    stacked = torch.cat([block_states, partial.unsqueeze(-2)], dim=-2).float()
    stacked = stacked * torch.rsqrt(stacked.square().mean(-1, keepdim=True) + eps)
    weights = (stacked @ queries.float().T * stacked.shape[-1] ** -0.5).softmax(dim=-2)
    return weights.transpose(-1, -2) @ stacked


def scored(forward, *inputs, frozen_queries=False):
    leaves = [t.detach().clone().requires_grad_() for t in inputs]
    if frozen_queries:
        leaves[-1].requires_grad_(False)
    out = forward(*leaves, 1e-6)
    probe = torch.linspace(-1.0, 1.0, out.numel()).view_as(out)
    (out * probe).sum().backward()
    return [out.detach()] + [leaf.grad for leaf in leaves]


torch.manual_seed(0)
mismatches = []
# 600 columns: several steps of the hidden loop at either state width, the last one ragged. Nine states, Inkling-2-
# Small's final residual, take the wide width.
for blocks, queries, block_dtype, partial_dtype in {cases}:
    block_states = torch.randn(2, 3, blocks, 600).to(block_dtype)
    partial = (3 * torch.randn(2, 3, 600)).to(partial_dtype)
    query = torch.randn(queries, 600)
    got = scored(attention_residual, block_states, partial, query)
    want = scored(matmuls, block_states, partial, query)
    frozen = scored(attention_residual, block_states, partial, query, frozen_queries=True)
    if frozen[3] is not None or any(not torch.equal(f, g) for f, g in zip(frozen[:3], got[:3])):
        mismatches.append(f"{{blocks}} blocks, {{queries}} queries: frozen queries change the other results")
    for name, g, w in zip(("out", "block_states", "partial", "queries"), got, want, strict=True):
        tolerance = 1e-5 if g.dtype == torch.float32 else 2e-2
        if g.dtype != w.dtype or not torch.allclose(g, w, rtol=tolerance, atol=tolerance):
            mismatches.append(f"{{blocks}} blocks, {{queries}} queries, {{block_dtype}}/{{partial_dtype}}: {{name}}")
print({marker!r} + "|".join(mismatches))
"""
_FP32 = "torch.float32"
_BF16 = "torch.bfloat16"


@pytest.mark.parametrize(
    "cases",
    [
        f"[(0, 1, {_FP32}, {_FP32}), (1, 3, {_FP32}, {_FP32}), (8, 4, {_FP32}, {_FP32})]",
        f"[(4, 1, {_BF16}, {_FP32}), (4, 3, {_BF16}, {_BF16})]",
    ],
    ids=["fp32", "bf16_blocks"],
)
def test_the_kernels_are_the_matmul_residual(cases):
    """fp32 holds every result to fp32 rounding; bf16 block states take the gradient in their dtype, where the two
    fp32 sums round to neighbouring values."""
    assert probe_findings(_PROBE.format(cases=cases, marker=_MARKER), _MARKER) == []


def test_the_comparison_sees_a_wrong_epsilon():
    """Anti-vacuity: a residual normalized with another epsilon is reported."""
    probe = _PROBE.format(cases=f"[(1, 1, {_FP32}, {_FP32})]", marker=_MARKER).replace(
        "got = scored(attention_residual,", "got = scored(lambda *a: attention_residual(*a[:3], 0.5),"
    )
    assert probe_findings(probe, _MARKER) != []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

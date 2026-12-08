#!/usr/bin/env python
"""The sigmoid-gate kernels (``halo/kernels/sigmoid_gate.py``) against Inkling-2-Mini's gated output projection on
upstream's forward: output and the gradients of the attention output and the layer input, under Triton's interpreter
in a fresh process."""

import pytest

from tests.common.repo import probe_findings

_MARKER = "SIGMOID_GATE_MISMATCHES:"
_PROBE = """
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.common.triton_interpreter import install_libdevice_stand_ins

install_libdevice_stand_ins()
from types import SimpleNamespace
import torch
import transformers.models.inkling2_loop.modeling_inkling2_loop as loop
from halo.kernels.sigmoid_gate import sigmoid_gate

torch.manual_seed(0)
projection = loop.Inkling2LoopGatedOutputProjection(SimpleNamespace(hidden_size=40), 3, 16).to({dtype})
inputs = torch.randn(2, 37, 48).to({dtype}), torch.randn(2, 37, 40).to({dtype})
mismatches = []
for kernel in (True, False):
    attn_output, hidden = (t.clone().requires_grad_() for t in inputs)
    if kernel:
        out = projection.linear(sigmoid_gate({gated}, projection.gate_proj(hidden)))
    else:
        out = projection(attn_output, hidden)
    (out.float() * torch.linspace(-1.0, 1.0, out.numel()).view_as(out)).sum().backward()
    mismatches.append((out.detach(), attn_output.grad, hidden.grad))
tolerance = 1e-5 if {dtype} == torch.float32 else 2e-2
found = [
    label
    for label, got, want in zip(("out", "attn_output", "hidden"), *mismatches)
    if not torch.allclose(got.float(), want.float(), rtol=tolerance, atol=tolerance)
]
print({marker!r} + "|".join(found))
"""


@pytest.mark.parametrize("dtype", ["torch.float32", "torch.bfloat16"], ids=["fp32", "bf16"])
def test_the_kernels_are_the_gated_output_projection(dtype):
    assert probe_findings(_PROBE.format(dtype=dtype, gated="attn_output", marker=_MARKER), _MARKER) == []


def test_the_comparison_sees_an_ungated_output():
    """Anti-vacuity: the gate's logits halved are reported."""
    probe = _PROBE.format(dtype="torch.float32", gated="attn_output", marker=_MARKER).replace(
        "projection.gate_proj(hidden))", "projection.gate_proj(hidden) / 2)"
    )
    assert probe_findings(probe, _MARKER) == ["out", "attn_output", "hidden"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

#!/usr/bin/env python
"""Inkling 2's softcapped SwiGLU on the fused GLU kernels (``GluCombine.softcapped_swiglu``) against the expert
activation upstream ships (``Inkling2LoopSoftcappedSwiGLU``): output and the packed ``[gate | up]`` gradient across both
softcaps' saturation, under Triton's interpreter in a fresh process; and its eager form, which the combine runs off
CUDA."""

from types import SimpleNamespace

import pytest
import torch
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopSoftcappedSwiGLU

from halo.kernels.fused_glu import GluCombine
from tests.common.repo import probe_findings

_CONFIG = SimpleNamespace(mlp_gate_softcap=4.0, mlp_up_softcap=25.0)
_MARKER = "SOFTCAPPED_GLU_MISMATCHES:"
_PROBE = """
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.common.triton_interpreter import install_libdevice_stand_ins

install_libdevice_stand_ins()
from types import SimpleNamespace
import torch
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopSoftcappedSwiGLU
from halo.kernels.fused_glu import GluCombine, _FusedPackedGLU

torch.manual_seed(0)
upstream = Inkling2LoopSoftcappedSwiGLU(SimpleNamespace(mlp_gate_softcap=4.0, mlp_up_softcap=25.0))
combine = GluCombine.softcapped_swiglu({gate_cap}, 25.0)
mismatches = []
for dtype in (torch.float32, torch.bfloat16):
    # Gates and ups out to several times each softcap.
    gate_up = (torch.randn(37, 2 * 300) * torch.cat([torch.full((300,), 6.0), torch.full((300,), 40.0)])).to(dtype)
    runs = []
    for forward in (lambda t: _FusedPackedGLU.apply(t, combine), lambda t: upstream(*t.chunk(2, dim=-1))):
        leaf = gate_up.clone().requires_grad_()
        out = forward(leaf)
        (out.float() * torch.linspace(-1.0, 1.0, out.numel()).view_as(out)).sum().backward()
        runs.append((out.detach(), leaf.grad))
    tolerance = 1e-5 if dtype == torch.float32 else 2e-2
    for label, got, want in zip(("out", "gate_up"), *runs):
        if got.dtype != want.dtype or not torch.allclose(got.float(), want.float(), rtol=tolerance, atol=tolerance):
            mismatches.append(f"{{dtype}}: {{label}}")
print({marker!r} + "|".join(mismatches))
"""


def test_the_kernels_are_the_upstream_activation():
    assert probe_findings(_PROBE.format(gate_cap="4.0", marker=_MARKER), _MARKER) == []


def test_the_comparison_sees_a_wrong_gate_softcap():
    """Anti-vacuity: a gate capped at another value is reported."""
    assert probe_findings(_PROBE.format(gate_cap="3.0", marker=_MARKER), _MARKER) != []


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_the_eager_form_is_the_upstream_activation_bit_for_bit(dtype):
    gate, up = (torch.randn(64, 128) * 6).to(dtype), (torch.randn(64, 128) * 40).to(dtype)
    upstream = Inkling2LoopSoftcappedSwiGLU(_CONFIG)
    torch.testing.assert_close(GluCombine.softcapped_swiglu(4.0, 25.0)(gate, up), upstream(gate, up), rtol=0, atol=0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

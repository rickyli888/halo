#!/usr/bin/env python
"""Inkling 2's short-convolution kernels (``halo/kernels/short_convolution.py``) against Inkling-2-Mini's convolution
modules on their eager forwards, static and dynamic taps: outputs and the gradients of the input and the dynamic taps'
projection input, over batched rows with a padding mask and over a packed row whose taps stop at document starts,
under Triton's interpreter in a fresh process; static taps keep no input for the backward."""

import pytest

from tests.common.repo import probe_findings

_MARKER = "SHORT_CONVOLUTION_MISMATCHES:"
_PROBE = """
import math
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.common.triton_interpreter import install_libdevice_stand_ins

install_libdevice_stand_ins()
import torch
import transformers.models.inkling2_loop.modeling_inkling2_loop as loop
from halo.kernels.short_convolution import short_convolution
from halo.models.families.inkling2 import apply_inkling2_patches

apply_inkling2_patches()
torch.manual_seed(0)
CHANNELS, HEADS, KERNEL, INPUT = 192, 3, 4, 40


def run(module, x, dynamic_input, mask, positions, kernel):
    x = x.detach().clone().requires_grad_()
    leaves = [x]
    if dynamic_input is not None:
        dynamic_input = dynamic_input.detach().clone().requires_grad_()
        leaves.append(dynamic_input)
    if kernel:
        if dynamic_input is None:
            kept = []
            with torch.autograd.graph.saved_tensors_hooks(lambda saved: kept.append(saved.data_ptr()) or saved, lambda kept: kept):
                out = short_convolution(x, module.conv1d.weight.squeeze(1).detach(), None, mask, positions, math.sqrt(5))
            if x.data_ptr() in kept:
                mismatches.append("static taps keep the input")
        else:
            batch, seq_len, _ = x.shape
            dynamic = module.weight_proj(dynamic_input).view(batch, seq_len, HEADS, KERNEL)
            out = short_convolution(x, module.static_weight.detach(), dynamic, mask, positions, math.sqrt(9))
    else:
        module.document_positions = positions
        out = module(x, dynamic_input, conv_mask=mask)
    probe = torch.linspace(-1.0, 1.0, out.numel()).view_as(out)
    (out.float() * probe).sum().backward()
    return [out.detach()] + [leaf.grad for leaf in leaves]


static = loop.Inkling2LoopShortConvolution(CHANNELS, KERNEL, 0, 0).float()
dynamic = loop.Inkling2LoopDynamicShortConvolution(CHANNELS, INPUT, HEADS, KERNEL, 0, 0)
with torch.no_grad():
    static.conv1d.weight.normal_()
    dynamic.static_weight.normal_()
packed = torch.tensor([[*range(9), *range(4), *range(1), *range(23)]])
mismatches = []
for name, module, dtype in {cases}:
    for rows, mask, positions in (
        (3, torch.rand(3, 37) > 0.2, None),
        (1, None, packed),
    ):
        x = torch.randn(rows, 37, CHANNELS).to(dtype)
        dynamic_input = torch.randn(rows, 37, INPUT).to(dtype) if name == "dynamic" else None
        got = run(module, x, dynamic_input, mask, positions, kernel=True)
        want = run(module, x, dynamic_input, mask, positions, kernel=False)
        tolerance = 1e-5 if dtype == torch.float32 else 2e-2
        for label, g, w in zip(("out", "x", "dynamic input"), got, want):
            if g.dtype != w.dtype or not torch.allclose(g.float(), w.float(), rtol=tolerance, atol=tolerance):
                mismatches.append(f"{{name}} {{dtype}} {{rows}} rows: {{label}}")
print({marker!r} + "|".join(mismatches))
"""


@pytest.mark.parametrize(
    "cases",
    [
        '[("static", static, torch.float32), ("dynamic", dynamic, torch.float32)]',
        '[("static", static, torch.bfloat16), ("dynamic", dynamic.to(torch.bfloat16), torch.bfloat16)]',
    ],
    ids=["fp32", "bf16"],
)
def test_the_kernels_are_the_module_forwards(cases):
    """fp32 holds every result to fp32 rounding; bf16 rounds the output and the input's gradient once, where the
    fp32 sums can land on neighbouring values."""
    assert probe_findings(_PROBE.format(cases=cases, marker=_MARKER), _MARKER) == []


def test_the_comparison_sees_a_tap_crossing_a_document_start():
    """Anti-vacuity: the kernel run without the packed row's positions reads across its documents."""
    probe = _PROBE.format(cases='[("static", static, torch.float32)]', marker=_MARKER).replace(
        "None, mask, positions, math.sqrt(5)", "None, mask, None, math.sqrt(5)"
    )
    assert probe_findings(probe, _MARKER) == ["static torch.float32 1 rows: out", "static torch.float32 1 rows: x"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

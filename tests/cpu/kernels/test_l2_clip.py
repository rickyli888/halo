#!/usr/bin/env python
"""Inkling 2's L2-clip kernels (``halo/kernels/l2_clip.py``) against Inkling-2-Mini's three clip modules on upstream's
forwards: outputs and input gradients over vectors on both sides of the threshold, the log-scale over positions past its
floor from a shared and a per-row ``position_ids``, under Triton's interpreter in a fresh process."""

import pytest

from tests.common.repo import probe_findings

_MARKER = "L2_CLIP_MISMATCHES:"
_PROBE = """
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.common.triton_interpreter import install_libdevice_stand_ins

install_libdevice_stand_ins()
from types import SimpleNamespace
import torch
import transformers.models.inkling2_loop.modeling_inkling2_loop as loop
from halo.kernels.l2_clip import l2_clip

torch.manual_seed(0)
HEADS, WIDTH, THRESHOLD = 3, 48, 4.0
config = SimpleNamespace(log_scaling_alpha=0.1, log_scaling_n_floor=8)
modules = {{
    "clip": loop.Inkling2LoopL2Clip(THRESHOLD),
    "scaled": loop.Inkling2LoopScaledL2Clip(HEADS, WIDTH, THRESHOLD),
    "log scaled": loop.Inkling2LoopLogScaledL2Clip(config, HEADS, WIDTH, THRESHOLD),
}}
with torch.no_grad():
    for module in modules.values():
        if hasattr(module, "scale"):
            module.scale.uniform_(0.5, 1.5)
            module.scale.requires_grad_(False)


def run(name, x, positions, kernel):
    module = modules[name]
    x = x.detach().clone().requires_grad_()
    if not kernel:
        out = module(x) if name == "clip" else module(x, positions)
    elif name == "clip":
        out = l2_clip(x, THRESHOLD)
    elif name == "scaled":
        out = l2_clip(x, THRESHOLD, module.scale)
    else:
        out = l2_clip(x, THRESHOLD, module.scale, positions, 0.1, 8.0)
    probe = torch.linspace(-1.0, 1.0, out.numel()).view_as(out)
    (out.float() * probe).sum().backward()
    return out.detach(), x.grad


mismatches = []
for dtype in {dtypes}:
    # Rows of norm 1 to 9 against a threshold of 4: both branches of the clip.
    x = torch.randn(2, 30, HEADS, WIDTH) * torch.linspace(1, 9, 30)[:, None, None] / WIDTH**0.5
    for positions in (torch.arange(30)[None] * 2, torch.stack([torch.arange(30), torch.arange(30).flip(0)])):
        for name in modules:
            got = run(name, x.to(dtype), positions, kernel=True)
            want = run(name, x.to(dtype), positions, kernel=False)
            tolerance = 1e-5 if dtype == torch.float32 else 2e-2
            for label, g, w in zip(("out", "x"), got, want):
                if g.dtype != w.dtype or not torch.allclose(g.float(), w.float(), rtol=tolerance, atol=tolerance):
                    mismatches.append(f"{{name}} {{dtype}} positions {{positions.shape[0]}}: {{label}}")
print({marker!r} + "|".join(mismatches))
"""


@pytest.mark.parametrize("dtypes", ["(torch.float32,)", "(torch.bfloat16,)"], ids=["fp32", "bf16"])
def test_the_kernels_are_the_clip_modules(dtypes):
    """fp32 holds every result to fp32 rounding; bf16 rounds once more inside the log-scaled clip, as upstream does."""
    assert probe_findings(_PROBE.format(dtypes=dtypes, marker=_MARKER), _MARKER) == []


def test_the_comparison_sees_a_wrong_log_floor():
    """Anti-vacuity: a log-scale with another floor is reported, on both position layouts."""
    probe = _PROBE.format(dtypes="(torch.float32,)", marker=_MARKER).replace(
        "positions, 0.1, 8.0)", "positions, 0.1, 4.0)"
    )
    assert probe_findings(probe, _MARKER) == [
        f"log scaled torch.float32 positions {rows}: {label}" for rows in (1, 2) for label in ("out", "x")
    ]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

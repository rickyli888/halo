#!/usr/bin/env python
"""Inkling-2-Mini's message-gate kernels (``halo/kernels/message_gate.py``) against the gate's eager forward
(``Inkling2LoopMessageGate`` under the family's patch): output and the gradients of the hidden state and the message,
both read as rows of a wider stack as the decoder hands them, under Triton's interpreter in a fresh process."""

import pytest

from tests.common.repo import probe_findings

_MARKER = "MESSAGE_GATE_MISMATCHES:"
_PROBE = """
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.common.triton_interpreter import install_libdevice_stand_ins

install_libdevice_stand_ins()
from types import SimpleNamespace
import torch
import transformers.models.inkling2_loop.modeling_inkling2_loop as loop
from halo.kernels.message_gate import message_gate_input, message_gate_mix
from halo.models.families.inkling2 import apply_inkling2_patches

apply_inkling2_patches()
torch.manual_seed(0)
HIDDEN = 1100
gate = loop.Inkling2LoopMessageGate(SimpleNamespace(hidden_size=HIDDEN, loop_gate_rank=16, rms_norm_eps=1e-6))
with torch.no_grad():
    for parameter in gate.parameters():
        parameter.normal_(0.0, 0.05)
gate = gate.to({dtype})


def run(stack, kernel):
    stack = stack.detach().clone().requires_grad_()
    hidden, message = stack.unbind(-2)[1:3]
    if kernel:
        inputs = message_gate_input(hidden, message, {eps}, gate.down_proj.weight.dtype)
        down = gate.down_proj(inputs).float()
        forget = gate.forget_gate_proj(down.to(gate.forget_gate_proj.weight.dtype))
        gain = gate.message_gate_proj(down.to(gate.message_gate_proj.weight.dtype))
        out = message_gate_mix(hidden, message, forget, gain)
    else:
        out = gate(hidden, message)
    probe = torch.linspace(-1.0, 1.0, out.numel()).view_as(out)
    (out * probe).sum().backward()
    return out.detach(), stack.grad


stack = 2 * torch.randn(2, 5, 4, HIDDEN)
got, want = run(stack, kernel=True), run(stack, kernel=False)
mismatches = [
    label
    for label, g, w in zip(("out", "states"), got, want)
    if g.dtype != w.dtype or not torch.allclose(g, w, rtol=1e-5, atol=1e-5)
]
print({marker!r} + "|".join(mismatches))
"""


def test_the_kernels_are_the_message_gate():
    """In fp32, to fp32 rounding; bf16 projections, whose rounding the interpreter does not reproduce, run in
    ``tests/gpu/models/test_inkling2_layer_kernels.py``."""
    assert probe_findings(_PROBE.format(dtype="torch.float32", eps="1e-6", marker=_MARKER), _MARKER) == []


def test_the_comparison_sees_a_wrong_epsilon():
    """Anti-vacuity: a gate normalized with another epsilon is reported."""
    assert probe_findings(_PROBE.format(dtype="torch.float32", eps="0.5", marker=_MARKER), _MARKER) != []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

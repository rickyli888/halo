#!/usr/bin/env python
"""The frozen head's loss (``halo/kernels/frozen_head_loss.py``) against fp32 logits under torch's cross-entropy: the
loss, the hidden states' gradient and the accuracy, under Triton's interpreter in a fresh process. The
interpreter cannot take the softcap, which ``tests/gpu/kernels/test_frozen_head_loss.py`` covers."""

import pytest

from tests.common.repo import probe_findings

_MARKER = "FROZEN_HEAD_MISMATCHES:"
_PROBE = """
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.common.triton_interpreter import install_libdevice_stand_ins

install_libdevice_stand_ins()
import torch
import torch.nn.functional as F
import halo.kernels.frozen_head_loss as head_loss

head_loss.logit_chunk_rows = lambda vocab_size: 4
torch.manual_seed(0)
weight = torch.randn({vocab}, 16)
targets = torch.randint(0, {vocab}, (10,))
targets[::3] = -100
got = torch.randn(10, 16, requires_grad=True)
want = got.detach().clone().requires_grad_()
loss, accuracy = head_loss.frozen_head_loss(got, weight, targets, None)
(3 * loss).backward()
logits = {logit_scale} * want @ weight.T
reference = F.cross_entropy(logits, targets)
(3 * reference).backward()
mismatches = [
    label
    for label, g, w in (
        ("loss", loss, reference),
        ("gradient", got.grad, want.grad),
        ("accuracy", accuracy, (logits.argmax(-1) == targets)[targets >= 0].float().mean()),
    )
    if not torch.allclose(g, w, rtol=1e-4, atol=1e-5)
]
print({marker!r} + "|".join(mismatches))
"""


def _mismatches(vocab, logit_scale):
    return probe_findings(_PROBE.format(vocab=vocab, logit_scale=logit_scale, marker=_MARKER), _MARKER)


@pytest.mark.parametrize("vocab", [17, 23], ids=["one-row-past", "seven-rows-past"])
def test_the_split_gemms_are_the_head_loss(vocab):
    assert _mismatches(vocab, 1.0) == []


def test_the_comparison_sees_scaled_logits():
    """Anti-vacuity: a reference over other logits is reported."""
    assert _mismatches(17, 0.5) != []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

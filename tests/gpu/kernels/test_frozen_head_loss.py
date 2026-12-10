#!/usr/bin/env python
"""The frozen head's loss against Liger's fused loss in bf16 at Inkling-2-Mini's softcap: the same loss and accuracy,
and an input gradient as close to fp64's. Run: ``python tests/gpu/kernels/test_frozen_head_loss.py``."""

import torch
import torch.nn.functional as F
from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy

from halo.kernels.frozen_head_loss import frozen_head_loss, splits_head

_VOCAB, _HIDDEN, _ROWS, _SOFTCAP = 20_003, 256, 700, 30.0


def _gap(got: torch.Tensor, want: torch.Tensor) -> float:
    return ((got.double() - want).norm() / want.norm()).item()


def main() -> None:
    torch.manual_seed(0)
    weight = 0.1 * torch.randn(_VOCAB, _HIDDEN, device="cuda", dtype=torch.bfloat16)
    states = torch.randn(_ROWS, _HIDDEN, device="cuda", dtype=torch.bfloat16)
    targets = torch.randint(0, _VOCAB, (_ROWS,), device="cuda")
    targets[::4] = -100
    ours, liger, exact = (states.detach().clone().requires_grad_() for _ in range(3))
    exact = exact.detach().double().requires_grad_()
    assert splits_head(ours, weight)
    assert not splits_head(ours, weight[:20_000])
    assert not splits_head(ours, weight.clone().requires_grad_())

    loss, accuracy = frozen_head_loss(ours, weight, targets, _SOFTCAP)
    loss.backward()
    reference = liger_fused_linear_cross_entropy(liger, weight, targets, softcap=_SOFTCAP, return_token_accuracy=True)
    reference.loss.backward()
    logits = _SOFTCAP * torch.tanh(exact @ weight.double().T / _SOFTCAP)
    F.cross_entropy(logits, targets).backward()

    torch.testing.assert_close(loss, reference.loss, rtol=1e-4, atol=0)
    torch.testing.assert_close(accuracy, reference.token_accuracy, rtol=0, atol=2 / _ROWS)
    ours_gap, liger_gap = _gap(ours.grad, exact.grad), _gap(liger.grad, exact.grad)
    print(f"gradient against fp64: ours {ours_gap:.2e}, Liger's {liger_gap:.2e}")
    assert ours_gap <= max(1.2 * liger_gap, 1e-2)


if __name__ == "__main__":
    main()
    print("PASSED")

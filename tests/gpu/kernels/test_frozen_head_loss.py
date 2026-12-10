#!/usr/bin/env python
"""The frozen head's bf16 loss under a softcap: the loss and accuracy of Liger's fused loss, and an input gradient no
further from fp64's than Liger's."""

import torch
import torch.nn.functional as F
from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy

from halo.kernels.frozen_head_loss import frozen_head_loss, supports_frozen_head_loss
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from tests.common.harness import gpu_test_main
from tests.common.numerics import fro_rel_err

VOCAB, HIDDEN, ROWS, SOFTCAP = 20_003, 256, 700, 30.0
LOSS_REL_ERR = 1e-4


def run(ctx) -> dict:
    generator = torch.Generator(device=ctx.device).manual_seed(0)
    like = {"device": ctx.device, "generator": generator}
    weight = 0.1 * torch.randn(VOCAB, HIDDEN, dtype=torch.bfloat16, **like)
    states = torch.randn(ROWS, HIDDEN, dtype=torch.bfloat16, **like)
    targets = torch.randint(0, VOCAB, (ROWS,), **like)
    targets[::4] = LABEL_IGNORE_INDEX

    ours = states.clone().requires_grad_()
    loss, accuracy = frozen_head_loss(ours, weight, targets, SOFTCAP)
    loss.backward()
    ligers = states.clone().requires_grad_()
    reference = liger_fused_linear_cross_entropy(ligers, weight, targets, softcap=SOFTCAP, return_token_accuracy=True)
    reference.loss.backward()
    exact = states.double().requires_grad_()
    logits = SOFTCAP * torch.tanh(exact @ weight.double().T / SOFTCAP)
    F.cross_entropy(logits, targets, ignore_index=LABEL_IGNORE_INDEX).backward()

    loss_err = abs(loss.item() / reference.loss.item() - 1)
    grad_err, liger_grad_err = fro_rel_err(ours.grad, exact.grad), fro_rel_err(ligers.grad, exact.grad)
    checks = {
        "loss_vs_liger": loss_err < LOSS_REL_ERR,
        "accuracy_vs_liger": abs(accuracy.item() - reference.token_accuracy.item()) < 2 / ROWS,
        "input_grad_vs_fp64": grad_err < 1.2 * liger_grad_err,
        "ignored_rows_take_no_grad": not ours.grad[::4].any(),
        "takes_an_unaligned_frozen_head": supports_frozen_head_loss(states, weight),
        "refuses_an_aligned_head": not supports_frozen_head_loss(states, weight[: VOCAB // 8 * 8]),
        "refuses_a_trained_head": not supports_frozen_head_loss(states, weight.clone().requires_grad_()),
    }
    metrics = {"loss_rel_err": loss_err, "input_grad_rel_fro": grad_err, "liger_input_grad_rel_fro": liger_grad_err}
    return {"checks": checks, "metrics": metrics}


main = gpu_test_main(exact_world_size=1, prefix="frozen_head_loss", partial_state=False)(run)

if __name__ == "__main__":
    main()

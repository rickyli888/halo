#!/usr/bin/env python
"""The fused causal-LM loss on Gemma 4's softcapped 262144 x 2816 head: its logits chunks against the byte budget and
against Liger's default chunking, read off the kernel's own launches, and its head gradient summed in fp32 against an
fp32 eager head, closer than Liger's bf16 sum over the same chunks."""

import types
from unittest.mock import patch

import torch
import torch.nn.functional as F
from liger_kernel.ops import fused_linear_cross_entropy as liger_flce
from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.model_loading.liger import cross_entropy
from halo.models.head_transform import HeadTransform
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err
from tests.common.rank_log import log

VOCAB, HIDDEN, SOFTCAP = 262144, 2816, 30.0
# Rows per launch: the budget's 512 rows of 512 KiB each, up to the length where Liger's own chunks reach that size.
EXPECTED_CHUNKS = {1024: 2, 4096: 8, 16384: 32, 32768: 64}
GRADIENT_ROWS = 4096


class _ChunkRecorder:
    """Stands in for Liger's cross-entropy kernel, recording each launch's rows (one program per row) before running
    the real one."""

    def __init__(self, kernel):
        self.kernel = kernel
        self.rows: list[int] = []

    def __getitem__(self, grid):
        self.rows.append(grid[0])
        return self.kernel[grid]


def _head(generator: torch.Generator) -> types.SimpleNamespace:
    lm_head = torch.nn.Linear(HIDDEN, VOCAB, bias=False, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        lm_head.weight.copy_(torch.randn(VOCAB, HIDDEN, device="cuda", generator=generator) * 0.02)
    return types.SimpleNamespace(lm_head=lm_head)


def _batch(rows: int, generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    hidden = torch.randn(1, rows, HIDDEN, device="cuda", generator=generator).bfloat16().requires_grad_()
    labels = torch.randint(0, VOCAB, (1, rows), device="cuda", generator=generator)
    labels[:, : rows // 8] = LABEL_IGNORE_INDEX
    return hidden, labels


def _fused_loss(model, hidden, labels) -> torch.Tensor:
    loss, _ = cross_entropy._fused_causal_lm_loss(model, HeadTransform(softcap=SOFTCAP), hidden, labels, None, {})
    return loss


def _recorded_chunks(loss_fn) -> list[int]:
    recorder = _ChunkRecorder(liger_flce.liger_cross_entropy_kernel)
    with patch.object(liger_flce, "liger_cross_entropy_kernel", recorder):
        loss_fn()
    return recorder.rows


def test_chunks_stay_within_the_budget_and_never_below_ligers_default():
    generator = torch.Generator(device="cuda").manual_seed(0)
    model = _head(generator)
    row_bytes = VOCAB * torch.bfloat16.itemsize
    for rows, expected in EXPECTED_CHUNKS.items():
        hidden, labels = _batch(rows, generator)
        chunks = _recorded_chunks(lambda: _fused_loss(model, hidden, labels))
        default = _recorded_chunks(
            lambda: liger_fused_linear_cross_entropy(
                hidden.view(rows, HIDDEN), model.lm_head.weight, labels.view(rows), softcap=SOFTCAP
            )
        )
        log(f"  {rows} rows: {len(chunks)} chunks of {max(chunks)} rows; Liger's default {len(default)}")
        assert sum(chunks) == rows, f"{rows}: the chunks cover {sum(chunks)} rows"
        assert len(chunks) == expected, f"{rows}: {len(chunks)} chunks, want {expected}"
        assert len(default) == 64, f"premise: Liger's default runs {len(default)} chunks at {rows} rows"
        assert max(chunks) * row_bytes <= max(cross_entropy.FLCE_CHUNK_BYTES, max(default) * row_bytes), (
            f"{rows}: a {max(chunks)}-row chunk exceeds both the budget and Liger's default chunk"
        )


def _fp32_head_gradient(model, hidden, labels) -> tuple[torch.Tensor, torch.Tensor]:
    weight = model.lm_head.weight.detach().float().requires_grad_()
    logits = hidden.detach().float().view(-1, HIDDEN) @ weight.T
    logits = SOFTCAP * torch.tanh(logits / SOFTCAP)
    targets = F.pad(labels, (0, 1), value=LABEL_IGNORE_INDEX)[:, 1:].reshape(-1)
    loss = F.cross_entropy(logits, targets, ignore_index=LABEL_IGNORE_INDEX)
    loss.backward()
    return loss.detach(), weight.grad


def test_the_head_gradient_sums_in_fp32():
    """At Liger's default chunk count, so only the accumulator's dtype differs from Liger's bf16 sum."""
    generator = torch.Generator(device="cuda").manual_seed(1)
    model = _head(generator)
    hidden, labels = _batch(GRADIENT_ROWS, generator)
    reference_loss, reference_grad = _fp32_head_gradient(model, hidden, labels)
    default_chunk_bytes = GRADIENT_ROWS // 64 * VOCAB * torch.bfloat16.itemsize
    errors = {}
    for accumulation in ("fp32", "bf16"):
        model.lm_head.weight.grad = None
        with patch.object(cross_entropy, "FLCE_CHUNK_BYTES", default_chunk_bytes):
            if accumulation == "fp32":
                losses = []
                chunks = _recorded_chunks(lambda: losses.append(_fused_loss(model, hidden, labels)))
                losses[0].backward()
                loss = losses[0].detach()
            else:
                shifted = F.pad(labels, (0, 1), value=LABEL_IGNORE_INDEX)[:, 1:].reshape(-1)
                liger_fused_linear_cross_entropy(
                    hidden.view(-1, HIDDEN), model.lm_head.weight, shifted, softcap=SOFTCAP
                ).backward()
        errors[accumulation] = fro_rel_err(model.lm_head.weight.grad, reference_grad)
    log(f"  head gradient against fp32: {errors}; loss {loss.item():.6f} against {reference_loss.item():.6f}")
    assert len(chunks) == 64, f"premise: {len(chunks)} chunks, want Liger's default 64"
    assert abs(loss - reference_loss) <= 1e-3 * reference_loss, "the fused loss differs from the fp32 eager head's"
    assert errors["fp32"] < errors["bf16"], f"the head gradient is no closer than a bf16 sum: {errors}"


@gpu_test_main(exact_world_size=1, prefix="fused_head_loss_chunks")
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(
        checks,
        "chunks_stay_within_the_budget_and_never_below_ligers_default",
        test_chunks_stay_within_the_budget_and_never_below_ligers_default,
    )
    record_check(checks, "the_head_gradient_sums_in_fp32", test_the_head_gradient_sums_in_fp32)
    return {"checks": checks}


if __name__ == "__main__":
    run()

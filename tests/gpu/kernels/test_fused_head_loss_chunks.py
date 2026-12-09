#!/usr/bin/env python
"""The fused causal-LM loss on Gemma 4's softcapped 262144 x 2816 head: its logits chunks against the byte budget and
against Liger's default chunking, read off the kernel's own launches; its loss against the eager head's; and the patched
backward's gradients against upstream's, bit for bit, with no host sync."""

import types
from unittest.mock import patch

import torch
import torch.nn.functional as F
from liger_kernel.ops import fused_linear_cross_entropy as liger_flce
from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy

from halo.kernels.logprobs import LABEL_IGNORE_INDEX, logit_chunk_rows
from halo.model_loading.liger import cross_entropy
from halo.models.head_transform import HeadTransform
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

VOCAB, HIDDEN, SOFTCAP = 262144, 2816, 30.0
# Chunks of the budget's 512 rows (256 MiB of bf16 logits), up to the length where Liger's own chunks reach that size.
EXPECTED_CHUNKS = {1024: 2, 4096: 8, 16384: 32, 32768: 64}
LOSS_ROWS = 4096
# Logits of about 30, Gemma 4's cap, from unit hidden states and 0.02-scale head rows.
LOGIT_REACH = 28.0
# Captured at import, before any toolkit forward is built: the backward the patch replaces.
UPSTREAM_BACKWARD = liger_flce.fused_linear_cross_entropy_backward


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
        assert max(chunks) <= max(logit_chunk_rows(VOCAB), max(default)), (
            f"{rows}: a {max(chunks)}-row chunk exceeds both the budget and Liger's default chunk"
        )


def _eager_loss(model, hidden, labels, softcap: float | None) -> torch.Tensor:
    # bf16 logits, as the kernel's GEMM writes them, then fp32.
    logits = (hidden.detach().view(-1, HIDDEN) @ model.lm_head.weight.detach().T).float()
    if softcap is not None:
        logits = softcap * torch.tanh(logits / softcap)
    targets = F.pad(labels, (0, 1), value=LABEL_IGNORE_INDEX)[:, 1:].reshape(-1)
    return F.cross_entropy(logits, targets, ignore_index=LABEL_IGNORE_INDEX)


def test_the_loss_is_the_softcapped_heads():
    """Hidden states scaled so the logits reach the cap, where an uncapped loss differs."""
    generator = torch.Generator(device="cuda").manual_seed(1)
    model = _head(generator)
    hidden, labels = _batch(LOSS_ROWS, generator)
    hidden = (hidden.detach() * LOGIT_REACH).requires_grad_()
    loss = _fused_loss(model, hidden, labels).detach()
    reference, uncapped = (_eager_loss(model, hidden, labels, cap) for cap in (SOFTCAP, None))
    log(f"  loss {loss.item():.6f} against the eager head's {reference.item():.6f}, uncapped {uncapped.item():.6f}")
    assert abs(uncapped - reference) > 100 * 1e-4 * reference, "premise: the cap does not move the loss"
    assert abs(loss - reference) <= 1e-4 * reference, "the fused loss differs from the eager head's"


def _backward(model, hidden, labels, kwargs: dict, *, sync_mode: str = "default") -> tuple[torch.Tensor, torch.Tensor]:
    """The head and hidden-state gradients of one fused loss, its backward run under ``sync_mode``."""
    model.lm_head.weight.grad, hidden.grad = None, None
    loss, _ = cross_entropy._fused_causal_lm_loss(model, HeadTransform(softcap=SOFTCAP), hidden, labels, None, kwargs)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode(sync_mode)
    try:
        loss.backward()
    finally:
        torch.cuda.set_sync_debug_mode("default")
    return model.lm_head.weight.grad.clone(), hidden.grad.clone()


def test_the_backward_scales_without_a_host_sync():
    """Under ``num_items_in_batch`` (the backward scales by 1/N) and a plain mean (it scales by 1.0, which upstream
    skips), the head and hidden-state gradients equal upstream's bit for bit, and only upstream's backward reads the
    device back. Building the toolkit forward installs the patch."""
    assert UPSTREAM_BACKWARD.__module__ == liger_flce.__name__, "premise: the captured backward is upstream's"
    generator = torch.Generator(device="cuda").manual_seed(2)
    model = _head(generator)
    hidden, labels = _batch(LOSS_ROWS, generator)
    supervised = (labels[:, 1:] != LABEL_IGNORE_INDEX).sum()
    for label, kwargs in (("num_items_in_batch", {"num_items_in_batch": supervised}), ("mean", {})):
        with patch.object(liger_flce, "fused_linear_cross_entropy_backward", UPSTREAM_BACKWARD):
            upstream = _backward(model, hidden, labels, kwargs)
            try:
                _backward(model, hidden, labels, kwargs, sync_mode="error")
            except RuntimeError:
                pass
            else:
                raise AssertionError(f"premise: upstream's backward ran under {label} with no host sync")
        with patch.object(liger_flce, "fused_linear_cross_entropy_backward", UPSTREAM_BACKWARD):
            cross_entropy.build_lce_forward()
            assert liger_flce.fused_linear_cross_entropy_backward is cross_entropy._scaled_flce_backward, (
                "building the fused forward did not patch Liger's backward"
            )
            patched = _backward(model, hidden, labels, kwargs, sync_mode="error")
        for name, got, want in zip(("head", "hidden"), patched, upstream, strict=True):
            assert torch.equal(got, want), f"{label}: the {name} gradient differs from upstream's"
        log(f"  {label}: head and hidden gradients bitwise equal to upstream's, backward sync-free")


@gpu_test_main(exact_world_size=1, prefix="fused_head_loss_chunks")
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(
        checks,
        "chunks_stay_within_the_budget_and_never_below_ligers_default",
        test_chunks_stay_within_the_budget_and_never_below_ligers_default,
    )
    record_check(checks, "the_loss_is_the_softcapped_heads", test_the_loss_is_the_softcapped_heads)
    record_check(checks, "the_backward_scales_without_a_host_sync", test_the_backward_scales_without_a_host_sync)
    return {"checks": checks}


if __name__ == "__main__":
    run()

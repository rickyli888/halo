#!/usr/bin/env python
"""Inkling 2's layer kernels against upstream's forwards at Inkling-2-Mini's widths, forward and backward: the static
and dynamic short convolutions, the three L2 clips, the output gate, the message gate and the softcapped SwiGLU. Each runs on its module
under ``HALO_INKLING2_KERNELS`` and with it off, in bf16 and fp32, over two padded rows and over one packed row; the
outputs and input gradients match within upstream's own rounding, and the share of bit-identical values is logged."""

import os
from types import SimpleNamespace

import torch
import transformers.models.inkling2_loop.modeling_inkling2_loop as loop

from halo.kernels.fused_glu import GluCombine
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

DEV = "cuda"
KNOB = "HALO_INKLING2_KERNELS"
HIDDEN, HEADS, KV_HEADS, HEAD_DIM, D_REL, KERNEL, TOKENS = 2304, 24, 8, 128, 16, 4, 2048
# One row of documents of 700, 1 and 1347 tokens, and two rows apart.
PACKED = torch.cat([torch.arange(700), torch.arange(1), torch.arange(1347)])[None]


def _layouts(generator: torch.Generator):
    """``(label, batch, padding mask, positions)``: two rows with padding, one packed row."""
    mask = torch.rand(2, TOKENS, device=DEV, generator=generator) > 0.05
    return (("two rows", 2, mask, None), ("packed", 1, None, PACKED.to(DEV)))


def _run(forward, inputs: list[torch.Tensor], knob: str):
    os.environ[KNOB] = knob
    leaves = [t.detach().clone().requires_grad_(t.is_floating_point()) for t in inputs]
    out = forward(*leaves)
    probe = torch.linspace(-1.0, 1.0, out.numel(), device=DEV).view_as(out)
    (out.float() * probe).sum().backward()
    return [out.detach()] + [leaf.grad for leaf in leaves if leaf.is_floating_point()]


def _compare(name: str, forward, inputs: list[torch.Tensor], tolerance: float) -> None:
    kernel = _run(forward, inputs, "1")
    upstream = _run(forward, inputs, "0")
    os.environ.pop(KNOB)
    shares = []
    for index, (got, want) in enumerate(zip(kernel, upstream, strict=True)):
        assert got.dtype == want.dtype, f"{name} result {index}: {got.dtype} against {want.dtype}"
        torch.testing.assert_close(got.float(), want.float(), rtol=tolerance, atol=tolerance, msg=f"{name} {index}")
        shares.append(f"{(got == want).float().mean().item():.4f}")
    log(f"  {name}: bit-identical share (out, grads) {', '.join(shares)}")


def _frozen(module: torch.nn.Module, dtype: torch.dtype, generator: torch.Generator) -> torch.nn.Module:
    module = module.to(DEV, dtype)
    with torch.no_grad():
        for parameter in module.parameters():
            parameter.copy_(torch.randn(parameter.shape, device=DEV, generator=generator) * 0.3 + 0.5)
    return module.requires_grad_(False)


def _tolerance(dtype: torch.dtype) -> float:
    return 1e-5 if dtype == torch.float32 else 3e-2


def check_convolutions(dtype: torch.dtype) -> None:
    generator = torch.Generator(device=DEV).manual_seed(0)
    static = _frozen(loop.Inkling2LoopShortConvolution(HIDDEN, KERNEL, 0, 0), torch.float32, generator)
    channels = KV_HEADS * HEAD_DIM
    dynamic = _frozen(loop.Inkling2LoopDynamicShortConvolution(channels, HIDDEN, KV_HEADS, KERNEL, 0, 0), dtype,
                      generator)  # fmt: skip
    for label, batch, mask, positions in _layouts(generator):
        static.document_positions = dynamic.document_positions = positions
        x = torch.randn(batch, TOKENS, HIDDEN, device=DEV, generator=generator).to(dtype)
        _compare(f"static convolution, {label}, {dtype}", lambda x: static(x, conv_mask=mask), [x], _tolerance(dtype))
        x = torch.randn(batch, TOKENS, channels, device=DEV, generator=generator).to(dtype)
        dynamic_input = torch.randn(batch, TOKENS, HIDDEN, device=DEV, generator=generator).to(dtype)
        _compare(
            f"dynamic convolution, {label}, {dtype}",
            lambda x, d: dynamic(x, d, conv_mask=mask),
            [x, dynamic_input],
            _tolerance(dtype),
        )


def _threshold(module: torch.nn.Module) -> float:
    return module.l2_clip.threshold if hasattr(module, "l2_clip") else module.threshold


def check_clips(dtype: torch.dtype) -> None:
    generator = torch.Generator(device=DEV).manual_seed(1)
    config = SimpleNamespace(log_scaling_alpha=0.1, log_scaling_n_floor=256)
    clips = {
        "key clip": (loop.Inkling2LoopL2Clip(22.6), KV_HEADS, HEAD_DIM),
        "query clip": (loop.Inkling2LoopScaledL2Clip(HEADS, HEAD_DIM, 22.6), HEADS, HEAD_DIM),
        "log-scaled query clip": (loop.Inkling2LoopLogScaledL2Clip(config, HEADS, HEAD_DIM, 22.6), HEADS, HEAD_DIM),
        "log-scaled relative clip": (loop.Inkling2LoopLogScaledL2Clip(config, HEADS, D_REL, 8.0), HEADS, D_REL),
    }
    for name, (module, heads, width) in clips.items():
        module = _frozen(module, dtype, generator)
        for label, batch, _, positions in _layouts(generator):
            # Norms from 0.5x to 2x the threshold.
            spread = torch.linspace(0.5, 2.0, TOKENS, device=DEV)[:, None, None] * _threshold(module) / width**0.5
            x = (torch.randn(batch, TOKENS, heads, width, device=DEV, generator=generator) * spread).to(dtype)
            row_positions = positions if positions is not None else torch.arange(TOKENS, device=DEV)[None]
            forward = (lambda x: module(x)) if name == "key clip" else (lambda x: module(x, row_positions))
            _compare(f"{name}, {label}, {dtype}", forward, [x], _tolerance(dtype))


def check_message_gate(dtype: torch.dtype) -> None:
    generator = torch.Generator(device=DEV).manual_seed(2)
    config = SimpleNamespace(hidden_size=HIDDEN, loop_gate_rank=64, rms_norm_eps=1e-6)
    gate = _frozen(loop.Inkling2LoopMessageGate(config), dtype, generator)
    with torch.no_grad():
        for parameter in gate.parameters():
            parameter.mul_(0.05)
    stack = torch.randn(1, TOKENS, 4, HIDDEN, device=DEV, generator=generator)
    _compare(
        f"message gate, {dtype} projections",
        lambda stack: gate(*stack.unbind(-2)[1:3]),
        [stack],
        _tolerance(dtype),
    )


def check_output_gate(dtype: torch.dtype) -> None:
    generator = torch.Generator(device=DEV).manual_seed(4)
    projection = _frozen(loop.Inkling2LoopGatedOutputProjection(SimpleNamespace(hidden_size=HIDDEN), HEADS, HEAD_DIM),
                         dtype, generator)  # fmt: skip
    with torch.no_grad():
        for parameter in projection.parameters():
            parameter.mul_(0.02)
    attn_output = torch.randn(2, TOKENS, HEADS * HEAD_DIM, device=DEV, generator=generator).to(dtype)
    hidden = torch.randn(2, TOKENS, HIDDEN, device=DEV, generator=generator).to(dtype)
    _compare(f"output gate, {dtype}", projection, [attn_output, hidden], _tolerance(dtype))


def check_softcapped_glu(dtype: torch.dtype) -> None:
    """Upstream's activation module against the fused combine, both directly: ``HALO_FUSED_GLU`` is read at import."""
    generator = torch.Generator(device=DEV).manual_seed(3)
    upstream = loop.Inkling2LoopSoftcappedSwiGLU(SimpleNamespace(mlp_gate_softcap=4.0, mlp_up_softcap=25.0))
    combine = GluCombine.softcapped_swiglu(4.0, 25.0)
    scale = torch.cat([torch.full((1152,), 4.0, device=DEV), torch.full((1152,), 20.0, device=DEV)])
    gate_up = (torch.randn(8 * TOKENS, 2 * 1152, device=DEV, generator=generator) * scale).to(dtype)
    kernel = _run(combine.packed, [gate_up], "1")
    reference = _run(lambda t: upstream(*t.chunk(2, dim=-1)), [gate_up], "1")
    os.environ.pop(KNOB)
    shares = []
    for got, want in zip(kernel, reference, strict=True):
        torch.testing.assert_close(got.float(), want.float(), rtol=_tolerance(dtype), atol=_tolerance(dtype))
        shares.append(f"{(got == want).float().mean().item():.4f}")
    log(f"  softcapped SwiGLU, {dtype}: bit-identical share (out, grad) {', '.join(shares)}")


@gpu_test_main(exact_world_size=1, prefix="inkling2_layer_kernels", partial_state=False)
def run(ctx) -> dict:
    apply_inkling2_patches()
    checks: dict[str, bool] = {}
    for dtype in (torch.bfloat16, torch.float32):
        suffix = str(dtype).removeprefix("torch.")
        record_check(checks, f"convolutions_{suffix}", lambda: check_convolutions(dtype))
        record_check(checks, f"clips_{suffix}", lambda: check_clips(dtype))
        record_check(checks, f"message_gate_{suffix}", lambda: check_message_gate(dtype))
        record_check(checks, f"output_gate_{suffix}", lambda: check_output_gate(dtype))
        record_check(checks, f"softcapped_glu_{suffix}", lambda: check_softcapped_glu(dtype))
    return {"checks": checks}


if __name__ == "__main__":
    run()

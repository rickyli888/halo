#!/usr/bin/env python
"""The wide-head attention (``halo/kernels/wide_head_attention.py``) against an fp64 per-document causal reference
under Triton's interpreter in a fresh process, at small tiles and several backward chunks; its launch keys against the
warm-up's; and its forward kernel compiling at head_dim 512 for every target."""

import pytest
import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo.kernels import wide_head_attention
from tests.common.repo import probe_findings

_MARKER = "WIDE_HEAD_FINDINGS:"
_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.cpu.kernels.test_wide_head_attention import {{check}}
print({_MARKER!r} + "|".join({{check}}()))
"""
_HEADS, _KV_HEADS, _HEAD_DIM = 4, 2, 64
# Per batch row, document lengths, a one-token document among them; 40 tokens leave a tail tile.
_PACKINGS = ([5, 20, 1, 14], [18, 22])
_TOLERANCE = 2e-2
_TARGETS = tuple(GPUTarget("cuda", arch, 32) for arch in (90, 100, 103))


def _use_small_tiles() -> None:
    """Two column slices, tiles that leave tails, and 16-token backward chunks, the last starting past key 0."""
    small = wide_head_attention.LaunchConfig(block_m=16, block_n=16, splits=2, warps=4, stages=1)
    wide_head_attention.launch_config = lambda device: small
    # The interpreter runs the kernels on CPU tensors, which the CUDA predicate refuses.
    wide_head_attention.supports_wide_head_attention = lambda query, key, value: True
    wide_head_attention._CHUNK_ALIGNMENT = 16
    wide_head_attention.BACKWARD_SCORE_BUDGET_BYTES = 16 * len(_PACKINGS) * _HEADS * 40 * 12


def _starts(packings: list[list[int]]) -> torch.Tensor:
    rows = []
    for lengths in packings:
        offsets = torch.tensor([0, *lengths]).cumsum(0)
        rows.append(offsets[:-1].repeat_interleave(torch.tensor(lengths)))
    return torch.stack(rows).int()


def _reference(query, key, value, starts, scale):
    seq = query.shape[2]
    key, value = (t.double().repeat_interleave(query.shape[1] // key.shape[1], 1) for t in (key, value))
    positions = torch.arange(seq)
    allowed = (positions[None, None] <= positions[None, :, None]) & (positions[None, None] >= starts[:, :, None])
    scores = (query.double() @ key.transpose(-1, -2) * scale).masked_fill(~allowed[:, None], float("-inf"))
    return (torch.softmax(scores, -1) @ value).transpose(1, 2)


def _inputs(packings: list[list[int]], seed: int = 0):
    generator = torch.Generator().manual_seed(seed)
    batch, seq = len(packings), sum(packings[0])

    def leaf(heads: int) -> torch.Tensor:
        return torch.randn(batch, heads, seq, _HEAD_DIM, generator=generator).half().requires_grad_()

    grad = torch.randn(batch, seq, _HEADS, _HEAD_DIM, generator=generator).half()
    return leaf(_HEADS), leaf(_KV_HEADS), leaf(_KV_HEADS), grad


def numerics_findings() -> list[str]:
    """Output and dQ/dK/dV of a packed batch against fp64, each within ``_TOLERANCE`` relative error."""
    _use_small_tiles()
    query, key, value, grad = _inputs(list(_PACKINGS))
    starts = _starts(list(_PACKINGS))
    scale = _HEAD_DIM**-0.5
    expected = _reference(query, key, value, starts, scale)
    expected.backward(grad.double())
    expected_grads = [t.grad.double() for t in (query, key, value)]
    for t in (query, key, value):
        t.grad = None
    out = wide_head_attention.wide_head_attention(query, key, value, starts, scale)
    out.backward(grad)
    findings = []
    actuals = (out, query.grad, key.grad, value.grad)
    for name, actual, reference in zip(("out", "dq", "dk", "dv"), actuals, (expected, *expected_grads), strict=True):
        error = ((actual.double() - reference).norm() / reference.norm()).item()
        if not error <= _TOLERANCE:
            findings.append(f"{name}: relative error {error:.3g} over {_TOLERANCE}")
    return findings


def launch_key_findings() -> list[str]:
    """Every row length, batch size, packing and chunk launches the binaries the warm-up compiled."""
    from tests.common.triton_launch_keys import moved_arguments, recorded_launch_keys  # noqa: PLC0415

    _use_small_tiles()
    kernels = (wide_head_attention._forward_kernel, wide_head_attention._score_gradients_kernel)
    with recorded_launch_keys(kernels) as launches:
        wide_head_attention.warm_wide_head_attention(
            _HEADS, _KV_HEADS, _HEAD_DIM, 1.0, dtype=torch.float16, device=torch.device("cpu")
        )
        warmed = {name: (names, key) for name, names, key in launches}
        launches.clear()
        for packings in ([[7]], [[33]], list(_PACKINGS), [[16, 16], [32]]):
            query, key, value, grad = _inputs(packings)
            wide_head_attention.wide_head_attention(query, key, value, _starts(packings), 0.5).backward(grad)
    findings = []
    for name, names, key in launches:
        moved = moved_arguments(names, key, warmed[name][1]) if name in warmed else ["every argument"]
        if moved:
            findings.append(f"{name}: {moved} specialize apart from the warm-up")
    return findings


@pytest.mark.parametrize("check", ("numerics_findings", "launch_key_findings"))
def test_interpreted_attention(check):
    assert probe_findings(_PROBE.format(check=check), _MARKER) == []


@pytest.mark.parametrize("target", _TARGETS, ids=lambda target: f"sm_{target.arch}")
def test_the_forward_compiles_at_head_dim_512_for_every_target(target):
    config = wide_head_attention.LAUNCH_CONFIGS.get(target.arch // 10, wide_head_attention.DEFAULT_LAUNCH_CONFIG)
    kernel = wide_head_attention._forward_kernel
    constexprs = {
        "HEAD_DIM": 512,
        "BLOCK_M": config.block_m,
        "BLOCK_N": config.block_n,
        "COLUMNS": 512 // config.splits,
    }
    pointers = {"Q": "*bf16", "K": "*bf16", "V": "*bf16", "OUT": "*bf16", "LSE": "*fp32", "STARTS": "*i32"}
    signature = {
        name: "constexpr" if name in constexprs else pointers.get(name, "fp32" if name == "scale_log2" else "i32")
        for name in kernel.arg_names
    }
    options = {"num_warps": config.warps, "num_stages": config.stages}
    compiled = triton.compile(
        ASTSource(fn=kernel, signature=signature, constexprs=constexprs), target=target, options=options
    )
    assert f'ttg.target = "cuda:{target.arch}"' in compiled.asm["ttgir"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

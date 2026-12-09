#!/usr/bin/env python
"""Which form Inkling 2's attention residuals, L2 clips and short convolutions take: the kernels on CUDA under
``HALO_INKLING2_KERNELS``, with the module's own frozen parameters and scalars, and upstream's forms with the knob off,
under autocast, past the residual kernel's state count or with a trained parameter; and the load-time warm-up of every
kernel layout of a tiny Inkling-2-Mini. The kernels themselves run in ``tests/cpu/kernels/`` and ``tests/gpu/models``."""

import math
from types import SimpleNamespace

import pytest
import torch
import transformers.models.inkling2_loop.modeling_inkling2_loop as loop
from transformers.models.inkling2.modeling_inkling2 import Inkling2BlockAttentionResidual

from halo.kernels.attention_residual import MAX_STATES
from halo.models import kernel_warmups
from halo.models.families import inkling2
from halo.models.families.inkling2 import (
    _block_attention_residual_forward,
    _layer_kernel_warmups,
    apply_inkling2_patches,
    warm_inkling2_layer_kernels,
)
from tests.common.inkling2 import tiny_inkling2_loop_config

KNOB = "HALO_INKLING2_KERNELS"
HEADS, WIDTH, CHANNELS, KERNEL, HIDDEN = 2, 8, 16, 4, 32


class _ReportsCuda(torch.Tensor):
    """Takes the CUDA branch without a GPU."""

    @property
    def is_cuda(self) -> bool:
        return True


@pytest.fixture
def kernel_calls(monkeypatch):
    """The kernels each patched forward launches, recorded with their arguments; the knob unset."""
    apply_inkling2_patches()
    monkeypatch.delenv(KNOB, raising=False)
    calls = []
    for name in ("l2_clip", "short_convolution"):
        monkeypatch.setattr(inkling2, name, lambda x, *args, _name=name: calls.append((_name, args)) or x)

    def residual(block_states, partial, queries, eps):
        calls.append(("attention_residual", (block_states.shape[-2], tuple(queries.shape), eps)))
        return torch.zeros(*partial.shape[:-1], queries.shape[0], HIDDEN)

    monkeypatch.setattr(inkling2, "attention_residual", residual)
    return calls


def _states(*shape: int) -> torch.Tensor:
    return torch.randn(*shape, dtype=torch.bfloat16).as_subclass(_ReportsCuda)


def _residual_call(blocks: int):
    config = SimpleNamespace(
        hidden_size=HIDDEN, loop_layer_index_start=2, loop_layer_index_end=4, _attn_implementation="eager"
    )
    module = Inkling2BlockAttentionResidual(config, num_queries=3)
    block_states = torch.randn(2, 5, blocks, HIDDEN).as_subclass(_ReportsCuda)
    partial = torch.randn(2, 5, HIDDEN).as_subclass(_ReportsCuda)
    return module, _block_attention_residual_forward(module, block_states, partial)


def test_a_residual_runs_the_kernel_under_the_knob(kernel_calls):
    module, outputs = _residual_call(4)
    assert kernel_calls == [("attention_residual", (4, (3, HIDDEN), module.norm.eps))]
    assert len(outputs) == 3


@pytest.mark.parametrize("off", ["knob", "autocast", "states"])
def test_the_knob_off_autocast_or_too_many_states_run_the_residual_matmuls(kernel_calls, monkeypatch, off):
    """Under autocast upstream's matmuls run in the autocast dtype, which the fp32 kernel does not compute."""
    if off == "knob":
        monkeypatch.setenv(KNOB, "0")
    if off == "autocast":
        monkeypatch.setattr(torch, "is_autocast_enabled", lambda device_type=None: True)
    _residual_call(MAX_STATES if off == "states" else 4)
    assert kernel_calls == []


def _clips():
    config = SimpleNamespace(log_scaling_alpha=0.1, log_scaling_n_floor=8192)
    return {
        "clip": loop.Inkling2LoopL2Clip(3.0),
        "scaled": loop.Inkling2LoopScaledL2Clip(HEADS, WIDTH, 3.0),
        "log scaled": loop.Inkling2LoopLogScaledL2Clip(config, HEADS, WIDTH, 3.0),
    }


def _frozen(module: torch.nn.Module) -> torch.nn.Module:
    return module.requires_grad_(False)


def test_each_clip_runs_the_kernel_with_its_own_terms(kernel_calls):
    clips = {name: _frozen(module) for name, module in _clips().items()}
    positions = torch.arange(5)[None]
    clips["clip"](_states(1, 5, HEADS, WIDTH))
    clips["scaled"](_states(1, 5, HEADS, WIDTH), positions)
    clips["log scaled"](_states(1, 5, HEADS, WIDTH), positions)
    assert [name for name, _ in kernel_calls] == ["l2_clip"] * 3
    assert kernel_calls[0][1] == (3.0,)
    assert kernel_calls[1][1][0] == 3.0 and kernel_calls[1][1][1] is clips["scaled"].scale
    threshold, scale, called_positions, alpha, floor = kernel_calls[2][1]
    assert (threshold, alpha, floor) == (3.0, 0.1, 8192.0) and scale is clips["log scaled"].scale
    assert called_positions is positions


def test_each_convolution_runs_the_kernel_with_its_taps_and_divisor(kernel_calls):
    static = _frozen(loop.Inkling2LoopShortConvolution(CHANNELS, KERNEL, 0, 0))
    dynamic = _frozen(loop.Inkling2LoopDynamicShortConvolution(CHANNELS, 12, HEADS, KERNEL, 0, 0))
    static(_states(2, 5, CHANNELS))
    dynamic(_states(2, 5, CHANNELS), torch.randn(2, 5, 12))
    (_, (taps, dynamic_taps, _, positions, divisor)), (_, dynamic_args) = kernel_calls
    assert taps.data_ptr() == static.conv1d.weight.data_ptr() and taps.shape == (CHANNELS, KERNEL)
    assert dynamic_taps is None and positions is None and divisor == math.sqrt(KERNEL + 1)
    assert dynamic_args[0] is dynamic.static_weight
    assert dynamic_args[1].shape == (2, 5, HEADS, KERNEL)
    assert dynamic_args[4] == math.sqrt(2 * KERNEL + 1)


def test_a_document_index_runs_upstreams_convolutions(kernel_calls):
    """Upstream keeps documents apart on ``seq_idx``, which the kernels do not read."""
    seq_idx = torch.zeros(1, 5, dtype=torch.int32)
    _frozen(loop.Inkling2LoopShortConvolution(CHANNELS, KERNEL, 0, 0))(_states(1, 5, CHANNELS), seq_idx=seq_idx)
    dynamic = _frozen(loop.Inkling2LoopDynamicShortConvolution(CHANNELS, 12, HEADS, KERNEL, 0, 0))
    dynamic(_states(1, 5, CHANNELS), torch.randn(1, 5, 12), seq_idx=seq_idx)
    assert kernel_calls == []


def test_a_one_dimensional_position_row_runs_upstreams_log_scaled_clip(kernel_calls):
    """Upstream broadcasts ``[T]`` positions over every row; the kernel reads a ``[B or 1, T]`` row."""
    _frozen(_clips()["log scaled"])(_states(2, 5, HEADS, WIDTH), torch.arange(5))
    assert [name for name, _ in kernel_calls] == ["l2_clip"]
    assert kernel_calls[0][1] == (3.0,)


@pytest.mark.parametrize("off", ["knob", "trained"])
def test_the_knob_off_or_a_trained_parameter_runs_upstream(kernel_calls, monkeypatch, off):
    if off == "knob":
        monkeypatch.setenv(KNOB, "0")
    modules = {name: module.requires_grad_(off == "trained") for name, module in _clips().items()}
    modules["scaled"](_states(1, 5, HEADS, WIDTH), None)
    modules["log scaled"](_states(1, 5, HEADS, WIDTH), torch.arange(5)[None])
    loop.Inkling2LoopShortConvolution(CHANNELS, KERNEL, 0, 0).requires_grad_(off == "trained")(_states(1, 5, CHANNELS))
    if off == "knob":
        modules["clip"](_states(1, 5, HEADS, WIDTH))
    # A trained scale leaves upstream's inner clip, which holds no parameter, on the kernel.
    assert [args for _, args in kernel_calls] == ([] if off == "knob" else [(3.0,)])


def test_the_warm_up_covers_every_kernel_layout():
    """Tiny Mini's sliding and full layers: the attention residuals at one, three and four queries, the static and
    dynamic convolutions, the query and relative-bias clips with and without the log-scale, the key clip, and the
    message gates; each layout once."""
    apply_inkling2_patches()
    model = loop.Inkling2LoopForConditionalGeneration(tiny_inkling2_loop_config())
    warmups = {}
    for module in model.modules():
        warmups.update(_layer_kernel_warmups(module, torch.bfloat16))
    text = tiny_inkling2_loop_config().text_config
    kinds = sorted((key[0], key[4] if key[0] in ("attention residual", "l2 clip") else None) for key in warmups)
    assert kinds == [
        ("attention residual", 1),
        ("attention residual", 3),
        ("attention residual", 4),
        ("dynamic convolution", None),
        ("l2 clip", text.d_rel),
        ("l2 clip", text.d_rel),
        ("l2 clip", text.head_dim),
        ("l2 clip", text.head_dim),
        ("l2 clip", text.head_dim),
        ("message gate", None),
        ("output gate", None),
        ("static convolution", None),
    ]


def test_the_warm_up_takes_the_input_dtype_past_a_quantized_projection():
    """A quantized gate projection (``uint8`` storage, as bitsandbytes keeps it) outputs the input's dtype."""
    projection = loop.Inkling2LoopGatedOutputProjection(SimpleNamespace(hidden_size=CHANNELS), HEADS, WIDTH)
    projection.gate_proj.weight = torch.nn.Parameter(
        torch.zeros(HEADS * WIDTH, CHANNELS, dtype=torch.uint8), requires_grad=False
    )
    (key,) = _layer_kernel_warmups(projection, torch.bfloat16)
    assert key[2:] == (torch.bfloat16, torch.bfloat16)


def test_the_warm_up_skips_a_model_off_cuda(monkeypatch):
    apply_inkling2_patches()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    calls = []
    for name in (
        "warm_attention_residual_kernels",
        "warm_short_convolution_kernels",
        "warm_l2_clip_kernels",
        "warm_message_gate_kernels",
        "warm_sigmoid_gate_kernels",
    ):
        monkeypatch.setattr(inkling2, name, lambda *args: calls.append(args))
    warm_inkling2_layer_kernels(loop.Inkling2LoopForConditionalGeneration(tiny_inkling2_loop_config()))
    assert calls == []


def test_the_patches_register_the_warm_up(monkeypatch):
    monkeypatch.setattr(kernel_warmups, "_warmups", [])
    apply_inkling2_patches()
    assert kernel_warmups._warmups == [warm_inkling2_layer_kernels]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

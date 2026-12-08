#!/usr/bin/env python
"""Which form Inkling 2's L2 clips and short convolutions take: the layer kernels on CUDA under
``HALO_INKLING2_KERNELS``, with the module's own frozen parameters and scalars, and upstream's forward with the knob off
or a trained parameter; and the load-time warm-up of every kernel layout of a tiny Inkling-2-Mini. The kernels
themselves run in ``tests/cpu/kernels/`` and ``tests/gpu/models/test_inkling2_layer_kernels.py``."""

import math
from types import SimpleNamespace

import pytest
import torch
import transformers.models.inkling2_loop.modeling_inkling2_loop as loop

from halo.models.families import inkling2
from halo.models.families.inkling2 import (
    _layer_kernel_warmups,
    apply_inkling2_patches,
    warm_inkling2_layer_kernels,
)
from tests.common.inkling2 import tiny_inkling2_loop_config

KNOB = "HALO_INKLING2_KERNELS"
HEADS, WIDTH, CHANNELS, KERNEL = 2, 8, 16, 4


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
    return calls


def _states(*shape: int) -> torch.Tensor:
    return torch.randn(*shape, dtype=torch.bfloat16).as_subclass(_ReportsCuda)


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


def test_the_warm_up_covers_every_layer_kernel_layout():
    """Tiny Mini's sliding and full layers: the static and dynamic convolutions, the query and relative-bias clips with
    and without the log-scale, the key clip, and the message gates; each layout once."""
    apply_inkling2_patches()
    model = loop.Inkling2LoopForConditionalGeneration(tiny_inkling2_loop_config())
    warmups = {}
    for module in model.modules():
        warmups.update(_layer_kernel_warmups(module, torch.bfloat16))
    text = tiny_inkling2_loop_config().text_config
    kinds = sorted((key[0], key[4] if key[0] == "l2 clip" else None) for key in warmups)
    assert kinds == [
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
        "warm_short_convolution_kernels",
        "warm_l2_clip_kernels",
        "warm_message_gate_kernels",
        "warm_sigmoid_gate_kernels",
    ):
        monkeypatch.setattr(inkling2, name, lambda *args: calls.append(args))
    warm_inkling2_layer_kernels(loop.Inkling2LoopForConditionalGeneration(tiny_inkling2_loop_config()))
    assert calls == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

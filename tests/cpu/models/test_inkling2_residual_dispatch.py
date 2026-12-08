#!/usr/bin/env python
"""Which form Inkling 2's attention residuals take: the kernel on CUDA under ``HALO_INKLING2_KERNELS``, the matmuls with
the knob off, under autocast and past the kernel's state count (logged once); and the load-time warm-up of the
kernels at each residual's own layout, skipping the knob off, a non-CUDA residual and a model without one. The kernels
themselves run in ``tests/cpu/kernels/test_attention_residual.py`` and ``tests/gpu/models``."""

import logging
from types import SimpleNamespace

import pytest
import torch
from transformers.models.inkling2.modeling_inkling2 import Inkling2BlockAttentionResidual
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopMessageAttentionResidual

from halo.kernels.attention_residual import MAX_STATES
from halo.models import kernel_warmups
from halo.models.families import inkling2
from halo.models.families.inkling2 import (
    _block_attention_residual_forward,
    apply_inkling2_patches,
    warm_inkling2_layer_kernels,
    warm_inkling2_residual_kernels,
)

KNOB = "HALO_INKLING2_KERNELS"
HIDDEN = 32
CUDA = torch.device("cuda", 0)


class _ReportsCuda(torch.Tensor):
    """Takes the residual's CUDA branch without a GPU."""

    @property
    def is_cuda(self) -> bool:
        return True


def _config():
    return SimpleNamespace(
        hidden_size=HIDDEN, loop_layer_index_start=2, loop_layer_index_end=4, _attn_implementation="eager"
    )


@pytest.fixture
def kernel_calls(monkeypatch):
    calls = []

    def record(block_states, partial, queries, eps):
        calls.append((block_states.shape[-2], tuple(queries.shape), eps))
        return torch.zeros(*partial.shape[:-1], queries.shape[0], HIDDEN)

    monkeypatch.setattr(inkling2, "attention_residual", record)
    monkeypatch.setattr(inkling2, "_warned_residual_fallbacks", set())
    return calls


def _call(blocks: int):
    module = Inkling2BlockAttentionResidual(_config(), num_queries=3)
    block_states = torch.randn(2, 5, blocks, HIDDEN).as_subclass(_ReportsCuda)
    partial = torch.randn(2, 5, HIDDEN).as_subclass(_ReportsCuda)
    return module, _block_attention_residual_forward(module, block_states, partial)


def test_cuda_runs_the_kernel_under_the_knob(kernel_calls, monkeypatch):
    monkeypatch.delenv(KNOB, raising=False)
    module, outputs = _call(4)
    assert kernel_calls == [(4, (3, HIDDEN), module.norm.eps)]
    assert len(outputs) == 3


@pytest.mark.parametrize("off", ["knob", "autocast"])
def test_the_knob_off_or_autocast_runs_the_matmuls(kernel_calls, monkeypatch, off):
    """Under autocast upstream's matmuls run in the autocast dtype, which the fp32 kernel does not compute."""
    monkeypatch.setenv(KNOB, "0" if off == "knob" else "1")
    if off == "autocast":
        monkeypatch.setattr(torch, "is_autocast_enabled", lambda device_type=None: True)
    _call(4)
    assert kernel_calls == []


def test_past_the_kernels_states_the_matmuls_run_with_one_warning(kernel_calls, monkeypatch, caplog):
    monkeypatch.delenv(KNOB, raising=False)
    with caplog.at_level(logging.WARNING, logger=inkling2.__name__):
        _call(MAX_STATES)
        _call(MAX_STATES)
    assert kernel_calls == []
    warnings = [record for record in caplog.records if "past the attention-residual kernel" in record.getMessage()]
    assert len(warnings) == 1, [record.getMessage() for record in caplog.records]
    _call(MAX_STATES - 1)
    assert [call[0] for call in kernel_calls] == [MAX_STATES - 1]


@pytest.fixture
def residual_model():
    return torch.nn.ModuleList(
        [
            Inkling2BlockAttentionResidual(_config()),
            Inkling2BlockAttentionResidual(_config(), num_queries=3),
            Inkling2LoopMessageAttentionResidual(_config()),
        ]
    )


@pytest.fixture
def warmed(monkeypatch):
    """The residuals moved to a CUDA device the host does not have; the warm-up runs on it, its kernels recorded."""
    calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    real = inkling2.inkling2_residual_layouts
    monkeypatch.setattr(
        inkling2, "inkling2_residual_layouts", lambda model: {(CUDA, *layout[1:]) for layout in real(model)}
    )
    monkeypatch.setattr(inkling2, "warm_attention_residual_kernels", lambda *arguments: calls.append(arguments))
    return calls


def test_the_warm_up_compiles_each_residual_layout(warmed, residual_model, monkeypatch):
    """A model without an input embedding takes both block dtypes the decoder can hand over."""
    monkeypatch.delenv(KNOB, raising=False)
    warm_inkling2_residual_kernels(residual_model)
    expected = {(CUDA, dtype, HIDDEN, queries) for dtype in (torch.bfloat16, torch.float32) for queries in (1, 3, 4)}
    assert sorted(warmed, key=str) == sorted(expected, key=str)


def test_the_warm_up_reads_the_input_embeddings_dtype(warmed, residual_model, monkeypatch):
    monkeypatch.delenv(KNOB, raising=False)
    residual_model.get_input_embeddings = lambda: torch.nn.Embedding(4, HIDDEN, dtype=torch.bfloat16)
    warm_inkling2_residual_kernels(residual_model)
    assert {call[1] for call in warmed} == {torch.bfloat16}


def test_the_knob_off_a_cpu_residual_or_no_residual_warms_nothing(residual_model, monkeypatch):
    calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(inkling2, "warm_attention_residual_kernels", lambda *arguments: calls.append(arguments))
    monkeypatch.delenv(KNOB, raising=False)
    warm_inkling2_residual_kernels(residual_model)
    warm_inkling2_residual_kernels(torch.nn.Linear(2, 2))
    monkeypatch.setenv(KNOB, "0")
    monkeypatch.setattr(inkling2, "inkling2_residual_layouts", lambda model: {(CUDA, HIDDEN, 1)})
    warm_inkling2_residual_kernels(residual_model)
    assert calls == []


def test_the_patches_register_the_warm_ups(monkeypatch):
    monkeypatch.setattr(kernel_warmups, "_warmups", [])
    apply_inkling2_patches()
    assert kernel_warmups._warmups == [warm_inkling2_residual_kernels, warm_inkling2_layer_kernels]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

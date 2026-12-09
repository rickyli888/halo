"""PEFT's LoRA ``Linear`` forward as one autograd node: the base GEMM, the adapter's two GEMMs and the scaled add, as
the ATen calls upstream's three module calls fold to, so the output and every gradient are bit-identical while the
forward issues a third of the ops and the backward runs one node in place of about fifteen."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from peft.tuners.lora.layer import Linear as LoraLinear
from torch.autograd.function import once_differentiable
from torch.nn.modules import module as module_hooks

from halo.env import env_flag
from halo.models.gradient_checkpointing import patch_layer_forward

UPSTREAM_LORA_LINEAR_FORWARD = LoraLinear.forward

_PLAIN_TENSOR_TYPES = (torch.Tensor, nn.Parameter)


def _scaled_add(out: torch.Tensor, delta: torch.Tensor, scaling: float) -> torch.Tensor:
    """``out + delta * scaling`` rounded as upstream rounds it: a power-of-two scaling is exact in the product, so the
    add takes it as ``alpha`` in one launch; any other rounds the product first."""
    if math.frexp(scaling)[0] == 0.5:
        return out.add_(delta, alpha=scaling)
    return out.add_(delta.mul_(scaling))


def _lora_forward(
    flat: torch.Tensor, weight: torch.Tensor, lora_a: torch.Tensor, lora_b: torch.Tensor, scaling: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(output, adapter hidden)`` of a 2-D input: the ``mm`` calls ``F.linear`` folds a contiguous input to."""
    hidden = flat.mm(lora_a.t())
    return _scaled_add(flat.mm(weight.t()), hidden.mm(lora_b.t()), scaling), hidden


class _LoraLinear(torch.autograd.Function):
    """Takes the input twice, the adapter's read first: its two gradients then reach the input's buffer one after the
    other, the adapter's first, as upstream's two branches hand them in, so the input's summed gradient rounds alike.
    Each gradient is the ``mm`` autograd forms for upstream's graph, a weight's ``grad.T @ input`` (its ``.t()``
    operand is column-major). The base weight is frozen."""

    @staticmethod
    def forward(ctx, adapter_input, base_input, weight, lora_a, lora_b, scaling):
        flat = adapter_input.view(-1, adapter_input.shape[-1])
        out, hidden = _lora_forward(flat, weight, lora_a, lora_b, scaling)
        ctx.save_for_backward(flat, hidden, weight, lora_a, lora_b)
        ctx.scaling, ctx.input_shape = scaling, adapter_input.shape
        return out.view(*adapter_input.shape[:-1], out.shape[-1])

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        flat, hidden, weight, lora_a, lora_b = ctx.saved_tensors
        needs_adapter_input, needs_base_input, _, needs_a, needs_b, _ = ctx.needs_input_grad
        grad_out = grad_out.reshape(-1, grad_out.shape[-1])
        scaled = grad_out * ctx.scaling
        grad_b = scaled.t().mm(hidden) if needs_b else None
        grad_hidden = scaled.mm(lora_b)
        grad_a = grad_hidden.t().mm(flat) if needs_a else None
        grad_adapter_input = grad_hidden.mm(lora_a).view(ctx.input_shape) if needs_adapter_input else None
        grad_base_input = grad_out.mm(weight).view(ctx.input_shape) if needs_base_input else None
        return grad_adapter_input, grad_base_input, None, grad_a, grad_b, None


def _fused_operands(layer: LoraLinear, x: torch.Tensor) -> tuple[torch.Tensor, ...] | None:
    """``(weight, lora_a, lora_b)`` where the forward is upstream's plain LoRA: one active adapter, no dropout, bias,
    variant or merge, a frozen unhooked ``nn.Linear`` base, a contiguous input of at least two dimensions (which
    ``F.linear`` folds to ``mm``), every operand a plain tensor of its dtype and autocast off; else None."""
    if layer.disable_adapters or layer.merged or len(layer.active_adapters) != 1:
        return None
    adapter = layer.active_adapters[0]
    if adapter not in layer.lora_A or adapter in layer.lora_variant or layer.lora_bias.get(adapter, False):
        return None
    base, down, up = layer.base_layer, layer.lora_A[adapter], layer.lora_B[adapter]
    if type(base) is not nn.Linear or base.bias is not None or base.weight.requires_grad:
        return None
    if not isinstance(layer.lora_dropout[adapter], nn.Identity):
        return None
    if any(module._forward_hooks or module._forward_pre_hooks for module in (base, down, up)):
        return None
    if module_hooks._global_forward_hooks or module_hooks._global_forward_pre_hooks:
        return None
    if type(x) is not torch.Tensor or x.dim() < 2 or not x.is_contiguous():
        return None
    operands = (base.weight, down.weight, up.weight)
    if any(type(tensor) not in _PLAIN_TENSOR_TYPES or tensor.dtype != x.dtype for tensor in operands):
        return None
    if torch.is_autocast_enabled(x.device.type):
        return None
    return operands


def _lora_linear_forward(self: LoraLinear, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
    operands = None if args or kwargs else _fused_operands(self, x)
    if operands is None:
        return UPSTREAM_LORA_LINEAR_FORWARD(self, x, *args, **kwargs)
    weight, lora_a, lora_b = operands
    scaling = self.scaling[self.active_adapters[0]]
    if torch.is_grad_enabled() and (x.requires_grad or lora_a.requires_grad or lora_b.requires_grad):
        return _LoraLinear.apply(x, x, weight, lora_a, lora_b, scaling)
    out = _lora_forward(x.view(-1, x.shape[-1]), weight, lora_a, lora_b, scaling)[0]
    return out.view(*x.shape[:-1], out.shape[-1])


def patch_peft_lora_linear_forward() -> None:
    """Install the one-node forward on PEFT's LoRA ``Linear`` unless ``HALO_FUSED_LORA_LINEAR=0``. Idempotent and
    process-wide; a call it does not cover runs upstream's forward."""
    if env_flag("HALO_FUSED_LORA_LINEAR", True) and LoraLinear.forward is UPSTREAM_LORA_LINEAR_FORWARD:
        patch_layer_forward(LoraLinear, _lora_linear_forward)

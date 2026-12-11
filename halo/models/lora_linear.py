"""PEFT's LoRA ``Linear`` forward as one autograd node: the base GEMM, the adapter's two GEMMs and the scaled add, as
the ATen calls upstream's three module calls fold to, so the output is bit-identical while the forward issues a third
of the ops. The backward is one node of five GEMMs in place of about fifteen nodes: the adapter gradients are
bit-identical too, and the input's is within rounding."""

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


def _is_power_of_two(scaling: float) -> bool:
    return math.frexp(scaling)[0] == 0.5


def _scaled_add(out: torch.Tensor, delta: torch.Tensor, scaling: float) -> torch.Tensor:
    """``out + delta * scaling`` rounded as upstream rounds it: a power-of-two scaling is exact in the product, so the
    add takes it as ``alpha`` in one launch; any other rounds the product first."""
    if _is_power_of_two(scaling):
        return out.add_(delta, alpha=scaling)
    return out.add_(delta.mul_(scaling))


def _scaled_mm(left: torch.Tensor, right: torch.Tensor, scaling: float) -> torch.Tensor:
    """``scaling * (left @ right)`` in one GEMM, which rounds ``scaling`` to the operands' dtype."""
    out = left.new_empty(left.shape[0], right.shape[1])
    return out.addmm_(left, right, beta=0, alpha=scaling)


def _lora_forward(
    flat: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    scaling: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(output, adapter hidden)`` of a 2-D input: the ``mm`` and ``addmm`` calls ``F.linear`` folds a contiguous
    input to."""
    hidden = flat.mm(lora_a.t())
    out = flat.mm(weight.t()) if bias is None else torch.addmm(bias, flat, weight.t())
    return _scaled_add(out, hidden.mm(lora_b.t()), scaling), hidden


class _LoraLinear(torch.autograd.Function):
    """The adapter gradients are upstream's bit for bit: a power-of-two scaling is exact as the ``alpha`` of their GEMMs,
    and any other multiplies the output's gradient first. The base's term of the input's gradient accumulates onto the
    adapter's inside its GEMM, rounding once where upstream rounds the term and then the sum. The base weight and
    bias are frozen."""

    @staticmethod
    def forward(ctx, x, weight, bias, lora_a, lora_b, scaling):
        flat = x.view(-1, x.shape[-1])
        out, hidden = _lora_forward(flat, weight, bias, lora_a, lora_b, scaling)
        ctx.save_for_backward(flat, hidden, weight, lora_a, lora_b)
        ctx.scaling, ctx.input_shape = scaling, x.shape
        return out.view(*x.shape[:-1], out.shape[-1])

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        flat, hidden, weight, lora_a, lora_b = ctx.saved_tensors
        needs_input, _, _, needs_a, needs_b, _ = ctx.needs_input_grad
        grad_out = grad_out.reshape(-1, grad_out.shape[-1])
        scaled, alpha = (grad_out, ctx.scaling) if _is_power_of_two(ctx.scaling) else (grad_out * ctx.scaling, 1.0)
        grad_b = _scaled_mm(scaled.t(), hidden, alpha) if needs_b else None
        grad_hidden = _scaled_mm(scaled, lora_b, alpha)
        grad_a = grad_hidden.t().mm(flat) if needs_a else None
        grad_input = None
        if needs_input:
            grad_input = grad_hidden.mm(lora_a).addmm_(grad_out, weight).view(ctx.input_shape)
        return grad_input, None, None, grad_a, grad_b, None


def _fused_operands(layer: LoraLinear, x: torch.Tensor) -> tuple[torch.Tensor | None, ...] | None:
    """``(weight, bias, lora_a, lora_b)`` where the forward is upstream's plain LoRA: one active adapter, no dropout,
    adapter bias, variant or merge, a frozen unhooked ``nn.Linear`` base, a contiguous input of at least two dimensions (which
    ``F.linear`` folds to ``mm``), every operand a plain tensor of its dtype and autocast off; else None."""
    if layer.disable_adapters or layer.merged or len(layer.active_adapters) != 1:
        return None
    adapter = layer.active_adapters[0]
    if adapter not in layer.lora_A or adapter in layer.lora_variant or layer.lora_bias.get(adapter, False):
        return None
    base, down, up = layer.base_layer, layer.lora_A[adapter], layer.lora_B[adapter]
    if type(base) is not nn.Linear or any(param.requires_grad for param in base.parameters()):
        return None
    if not isinstance(layer.lora_dropout[adapter], nn.Identity):
        return None
    if any(module._forward_hooks or module._forward_pre_hooks for module in (base, down, up)):
        return None
    if module_hooks._global_forward_hooks or module_hooks._global_forward_pre_hooks:
        return None
    if type(x) is not torch.Tensor or x.dim() < 2 or not x.is_contiguous():
        return None
    operands = (base.weight, base.bias, down.weight, up.weight)
    tensors = [tensor for tensor in operands if tensor is not None]
    if any(type(tensor) not in _PLAIN_TENSOR_TYPES or tensor.dtype != x.dtype for tensor in tensors):
        return None
    if torch.is_autocast_enabled(x.device.type):
        return None
    return operands


def _lora_linear_forward(self: LoraLinear, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
    operands = None if args or kwargs else _fused_operands(self, x)
    if operands is None:
        return UPSTREAM_LORA_LINEAR_FORWARD(self, x, *args, **kwargs)
    weight, bias, lora_a, lora_b = operands
    scaling = self.scaling[self.active_adapters[0]]
    if torch.is_grad_enabled() and (x.requires_grad or lora_a.requires_grad or lora_b.requires_grad):
        return _LoraLinear.apply(x, weight, bias, lora_a, lora_b, scaling)
    out = _lora_forward(x.view(-1, x.shape[-1]), weight, bias, lora_a, lora_b, scaling)[0]
    return out.view(*x.shape[:-1], out.shape[-1])


def patch_peft_lora_linear_forward() -> None:
    """Install the one-node forward on PEFT's LoRA ``Linear`` unless ``HALO_FUSED_LORA_LINEAR=0``. Idempotent and
    process-wide; a call it does not cover runs upstream's forward."""
    if env_flag("HALO_FUSED_LORA_LINEAR", True) and LoraLinear.forward is UPSTREAM_LORA_LINEAR_FORWARD:
        patch_layer_forward(LoraLinear, _lora_linear_forward)

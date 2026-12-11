"""``patch_peft_lora_linear_forward``: PEFT's LoRA ``Linear`` as one autograd node, its output and adapter gradients
bitwise equal to upstream's three module calls and its input's gradient, summed with another reader's, within rounding,
under grad and no-grad, and upstream's forward wherever the fused one does not apply."""

import pytest
import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from peft.tuners.lora.layer import Linear as LoraLinear
from torch.utils._python_dispatch import TorchDispatchMode

from halo.models import lora_linear
from halo.models.lora_linear import UPSTREAM_LORA_LINEAR_FORWARD, patch_peft_lora_linear_forward

_WIDTH, _OUT, _TOKENS = 64, 48, 24


class _Block(nn.Module):
    """Two readers of one hidden state, as an attention's projections read the layer input."""

    def __init__(self, bias: bool = False):
        super().__init__()
        self.proj = nn.Linear(_WIDTH, _OUT, bias=bias)
        self.other = nn.Linear(_WIDTH, _OUT, bias=False)

    def forward(self, hidden):
        return self.proj(hidden) * self.other(hidden)


def _model(dtype: torch.dtype, *, alpha: int = 32, dropout: float = 0.0, bias: bool = False):
    torch.manual_seed(0)
    block = _Block(bias).to(dtype)
    config = LoraConfig(r=8, lora_alpha=alpha, lora_dropout=dropout, target_modules=["proj"])
    model = get_peft_model(block, config, autocast_adapter_dtype=False)
    for name, param in model.named_parameters():
        if "lora_B" in name:  # PEFT starts B at zero, which would hide the adapter's terms
            nn.init.normal_(param, std=0.05)
    return model


def _run(model, forward, hidden: torch.Tensor, *, grad: bool = True):
    """Output, the input's gradient and each adapter weight's gradient under ``forward``."""
    hidden = hidden.detach().requires_grad_(grad)
    original = LoraLinear.forward
    LoraLinear.forward = forward
    try:
        model.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(grad):
            out = model(hidden)
        if not grad:
            return [out]
        out.backward(torch.randn(out.shape, generator=torch.Generator().manual_seed(1)).to(out))
    finally:
        LoraLinear.forward = original
    adapters = [param.grad for name, param in model.named_parameters() if "lora_" in name]
    return [out, hidden.grad, *adapters]


def _assert_bitwise(expected, actual):
    assert len(expected) == len(actual)
    for reference, fused in zip(expected, actual, strict=True):
        assert reference.dtype == fused.dtype
        assert torch.equal(reference, fused)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("alpha", [32, 12], ids=["power-of-two-scaling", "other-scaling"])
@pytest.mark.parametrize("bias", [False, True], ids=["no-bias", "frozen-bias"])
def test_fused_forward_and_gradients_match_upstream(dtype, alpha, bias):
    model = _model(dtype, alpha=alpha, bias=bias)
    hidden = torch.randn(2, _TOKENS, _WIDTH, generator=torch.Generator().manual_seed(2)).to(dtype)
    expected = _run(model, UPSTREAM_LORA_LINEAR_FORWARD, hidden)
    actual = _run(model, lora_linear._lora_linear_forward, hidden)
    input_grad, fused_input_grad = expected.pop(1), actual.pop(1)
    _assert_bitwise(expected, actual)
    # The terms round at their own magnitude, so an entry that cancels is held to the largest one's.
    atol = 4 * torch.finfo(dtype).eps * input_grad.abs().max().item()
    torch.testing.assert_close(fused_input_grad, input_grad, rtol=0.0, atol=atol)


class _ArithmeticOps(TorchDispatchMode):
    """The GEMMs, adds and multiplies run under it, each a launch on CUDA."""

    def __init__(self):
        super().__init__()
        self.names = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name = func.overloadpacket.__name__
        if name in ("mm", "addmm", "addmm_", "add", "add_", "mul", "mul_"):
            self.names.append(name)
        return func(*args, **(kwargs or {}))


def test_the_backward_is_five_gemms_under_a_power_of_two_scaling(monkeypatch):
    layer = _model(torch.float32).base_model.model.proj
    monkeypatch.setattr(LoraLinear, "forward", lora_linear._lora_linear_forward)
    out = layer(torch.randn(_TOKENS, _WIDTH, requires_grad=True))
    with _ArithmeticOps() as ops:
        out.backward(torch.ones_like(out))
    assert sorted(ops.names) == ["addmm_", "addmm_", "addmm_", "mm", "mm"]


def test_fused_no_grad_forward_matches_upstream_bitwise():
    model = _model(torch.bfloat16)
    hidden = torch.randn(_TOKENS, _WIDTH, generator=torch.Generator().manual_seed(3)).to(torch.bfloat16)
    expected = _run(model, UPSTREAM_LORA_LINEAR_FORWARD, hidden, grad=False)
    _assert_bitwise(expected, _run(model, lora_linear._lora_linear_forward, hidden, grad=False))


def test_fused_forward_builds_one_node():
    model = _model(torch.float32)
    LoraLinear.forward = lora_linear._lora_linear_forward
    try:
        out = model.base_model.model.proj(torch.randn(_TOKENS, _WIDTH, requires_grad=True))
    finally:
        LoraLinear.forward = UPSTREAM_LORA_LINEAR_FORWARD
    assert type(out.grad_fn).__name__ == "_LoraLinearBackward"


@pytest.mark.parametrize(
    "setup",
    [
        pytest.param(lambda: _trained_bias(_model(torch.float32, bias=True)), id="trained-base-bias"),
        pytest.param(lambda: _model(torch.float32, dropout=0.1), id="dropout"),
        pytest.param(lambda: _disabled(_model(torch.float32)), id="adapters-disabled"),
        pytest.param(lambda: _hooked(_model(torch.float32)), id="hooked-base"),
    ],
)
def test_uncovered_calls_take_upstream_forward(setup):
    model = setup()
    layer = model.base_model.model.proj
    assert lora_linear._fused_operands(layer, torch.randn(_TOKENS, _WIDTH)) is None


def test_non_contiguous_input_takes_upstream_forward():
    layer = _model(torch.float32).base_model.model.proj
    assert lora_linear._fused_operands(layer, torch.randn(_WIDTH, _TOKENS).t()) is None
    assert lora_linear._fused_operands(layer, torch.randn(_TOKENS, _WIDTH)) is not None


def _trained_bias(model):
    model.base_model.model.proj.base_layer.bias.requires_grad_(True)
    return model


def _disabled(model):
    model.base_model.disable_adapter_layers()
    return model


def _hooked(model):
    model.base_model.model.proj.base_layer.register_forward_hook(lambda *_: None)
    return model


def test_patch_installs_once_and_honors_the_switch(monkeypatch):
    monkeypatch.setattr(LoraLinear, "forward", UPSTREAM_LORA_LINEAR_FORWARD)
    monkeypatch.setenv("HALO_FUSED_LORA_LINEAR", "0")
    patch_peft_lora_linear_forward()
    assert LoraLinear.forward is UPSTREAM_LORA_LINEAR_FORWARD
    monkeypatch.delenv("HALO_FUSED_LORA_LINEAR")
    patch_peft_lora_linear_forward()
    patch_peft_lora_linear_forward()
    assert LoraLinear.forward is lora_linear._lora_linear_forward


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

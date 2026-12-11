#!/usr/bin/env python
"""Liger's fused loss trains the head transform each family declares on its ``HeadTransformSpec``. The kernel is
Triton-only, so torch computes the same contraction and softcap here."""

import functools
import types

import pytest
import torch
import torch.nn.functional as F
from transformers import (
    Cohere2Config,
    Cohere2ForCausalLM,
    Gemma4Config,
    Gemma4ForCausalLM,
    Gemma4ForConditionalGeneration,
    Gemma4TextConfig,
    Inkling2ForCausalLM,
    Inkling2LoopConfig,
    Inkling2LoopForConditionalGeneration,
    Inkling2TextConfig,
    NemotronHConfig,
    NemotronHForCausalLM,
)
from transformers.loss.loss_utils import ForCausalLMLoss
from transformers.models.cohere2_moe import Cohere2MoeConfig, Cohere2MoeForCausalLM
from transformers.models.glm4_moe_lite import Glm4MoeLiteConfig, Glm4MoeLiteForCausalLM

from halo.model_loading.liger import cross_entropy
from halo.model_loading.liger.family_specs import LIGER_FAMILY_SPECS
from halo.model_loading.liger.fused_modules import apply_fused_modules_to_model
from halo.models.families.inkling2 import apply_inkling2_patches
from halo.models.families.nemotron_h import apply_nemotron_h_patches
from halo.models.head_transform import HeadTransform
from halo.models.introspection.config_access import text_config
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, TINY_INKLING2_TEXT, TINY_INKLING2_VISION
from tests.common.models import (
    TINY_ALTERNATING_SLIDING_CONFIG,
    TINY_COHERE2_MOE_CONFIG,
    TINY_GEMMA4_MOE_CONFIG,
    TINY_GEMMA4_VISION_CONFIG,
    TINY_GLM4_MOE_LITE_CONFIG,
    TINY_NEMOTRON_H_CONFIG,
)

# Four times the class default (0.0625), so a stale default would train a different loss.
LOGIT_SCALE = 0.25
# Small enough for random-init logits to saturate the cap on some positions and stay linear on others.
SOFTCAP = 0.05


def _gemma4_wrapper_config(**text_overrides) -> Gemma4Config:
    return Gemma4Config(
        text_config={**TINY_GEMMA4_MOE_CONFIG, **text_overrides},
        vision_config=dict(TINY_GEMMA4_VISION_CONFIG),
        audio_config=None,
    )


def _inkling2_loop_wrapper_config(**text_overrides) -> Inkling2LoopConfig:
    return Inkling2LoopConfig(
        text_config={**TINY_INKLING2_LOOP_TEXT, **INKLING2_FULL_HEAD, **text_overrides},
        vision_config=dict(TINY_INKLING2_VISION),
    )


# The batch draws labels from the whole vocabulary, so the head keeps every row.
INKLING2_FULL_HEAD = {"unpadded_vocab_size": TINY_INKLING2_TEXT["vocab_size"]}
FAMILIES = {
    "cohere2": (Cohere2Config, Cohere2ForCausalLM, TINY_ALTERNATING_SLIDING_CONFIG),
    "cohere2_moe": (Cohere2MoeConfig, Cohere2MoeForCausalLM, TINY_COHERE2_MOE_CONFIG),
    "glm4_moe_lite": (Glm4MoeLiteConfig, Glm4MoeLiteForCausalLM, TINY_GLM4_MOE_LITE_CONFIG),
    "nemotron_h": (NemotronHConfig, NemotronHForCausalLM, TINY_NEMOTRON_H_CONFIG),
    "gemma4_text": (Gemma4TextConfig, Gemma4ForCausalLM, TINY_GEMMA4_MOE_CONFIG),
    "gemma4": (_gemma4_wrapper_config, Gemma4ForConditionalGeneration, {}),
    "inkling2_text": (Inkling2TextConfig, Inkling2ForCausalLM, {**TINY_INKLING2_TEXT, **INKLING2_FULL_HEAD}),
    "inkling2_loop": (_inkling2_loop_wrapper_config, Inkling2LoopForConditionalGeneration, {}),
}
# The spec claiming each family, which a wrapper resolves through its text tower.
SPEC_MODEL_TYPES = {"gemma4": "gemma4_text"}


def _torch_fused_loss(
    hidden_states, lm_head_weight, labels, hidden_size, shift_labels=None, final_logit_softcapping=None, **kwargs
):
    """``LigerForCausalLMLoss``'s contraction and softcap on any device."""
    logits = hidden_states.reshape(-1, hidden_size) @ lm_head_weight.T
    logits = logits.view(*hidden_states.shape[:-1], -1)
    if final_logit_softcapping is not None:
        logits = torch.tanh(logits / final_logit_softcapping) * final_logit_softcapping
    return ForCausalLMLoss(logits, labels, vocab_size=logits.shape[-1], shift_labels=shift_labels, **kwargs)


def _tiny_fused_model(family: str, monkeypatch, **overrides):
    config_cls, model_cls, tiny = FAMILIES[family]
    torch.manual_seed(0)
    model = model_cls(config_cls(**{**tiny, **overrides})).train()
    spec_model_type = SPEC_MODEL_TYPES.get(family, family)
    spec = next(spec for spec in LIGER_FAMILY_SPECS if spec_model_type in spec.model_types)
    apply_fused_modules_to_model(model, spec, {"fused_linear_cross_entropy": True})
    monkeypatch.setattr(cross_entropy, "LigerForCausalLMLoss", _torch_fused_loss)
    return model


def _batch(model) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(1)
    input_ids = torch.randint(0, text_config(model.config).vocab_size, (2, 12), generator=generator)
    labels = input_ids.clone()
    labels[:, :3] = -100
    return input_ids, labels


@pytest.mark.parametrize("num_items", [None, 5], ids=["mean", "window-count"])
def test_the_fused_loss_projects_only_supervised_rows(num_items, monkeypatch):
    projected = []

    def torch_fused_loss(hidden, weight, target, num_items_in_batch, ignore_index, **kwargs):
        projected.append(hidden.shape[0])
        total = F.cross_entropy(hidden @ weight.T, target, ignore_index=ignore_index, reduction="sum")
        return total / ((target != ignore_index).sum() if num_items_in_batch is None else num_items_in_batch)

    monkeypatch.setattr(cross_entropy, "_LIGER_FUSED_LOSS", torch_fused_loss)
    torch.manual_seed(0)
    weight = torch.randn(11, 8)
    target = torch.tensor([3, -100, 0, -100, 10, 7])
    hidden = torch.randn(6, 8, requires_grad=True)
    reference = hidden.detach().clone().requires_grad_()
    loss = cross_entropy._supervised_rows_fused_loss(hidden, weight, target, num_items)
    loss.backward()
    expected = torch_fused_loss(reference, weight, target, num_items, -100)
    expected.backward()
    assert projected == [4, 6]
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(hidden.grad, reference.grad)


@pytest.mark.parametrize("family", ["cohere2", "cohere2_moe"])
def test_fused_loss_trains_the_configured_logit_scale(family, monkeypatch):
    model = _tiny_fused_model(family, monkeypatch, logit_scale=LOGIT_SCALE)
    config_cls = FAMILIES[family][0]
    assert model.config.logit_scale == model.logit_scale == LOGIT_SCALE != config_cls().logit_scale
    input_ids, labels = _batch(model)
    with torch.no_grad():
        native = type(model).forward(model, input_ids=input_ids, labels=labels)
        fused = model(input_ids=input_ids, labels=labels)
        unfused = model(input_ids=input_ids, labels=labels, skip_logits=False)
    assert fused.logits is None, "the forward did not take the fused path"
    torch.testing.assert_close(fused.loss, native.loss)
    torch.testing.assert_close(unfused.logits, native.logits)
    torch.testing.assert_close(unfused.loss, native.loss)


def _loss_and_head_grad(model, forward, **inputs):
    model.zero_grad()
    outputs = forward(**inputs)
    outputs.loss.backward()
    return outputs, model.lm_head.weight.grad.clone()


@pytest.mark.parametrize("family", ["gemma4_text", "gemma4", "inkling2_text", "inkling2_loop"])
def test_fused_loss_trains_the_softcap(family, monkeypatch):
    """The wrapper reads the cap off its text sub-config, as its own forward does."""
    model = _tiny_fused_model(family, monkeypatch, final_logit_softcapping=SOFTCAP)
    input_ids, labels = _batch(model)
    native, native_grad = _loss_and_head_grad(
        model, functools.partial(type(model).forward, model), input_ids=input_ids, labels=labels
    )
    fused, fused_grad = _loss_and_head_grad(model, model, input_ids=input_ids, labels=labels)
    assert fused.logits is None, "the forward did not take the fused path"
    torch.testing.assert_close(fused.loss, native.loss)
    torch.testing.assert_close(fused_grad, native_grad)

    # Anti-vacuity: the cap moves the loss at this scale. Inkling 2's config takes only a float, so a cap far past the
    # logits stands for none.
    text_config(model.config).final_logit_softcapping = 1e4
    uncapped, _ = _loss_and_head_grad(model, model, input_ids=input_ids, labels=labels)
    assert not torch.allclose(uncapped.loss, native.loss)


def test_fused_loss_scores_only_the_kept_vocabulary_under_the_softcap(monkeypatch):
    """Inkling 2's head shape: the padded rows are cut before the softcap, so they never enter the softmax."""
    model = _tiny_fused_model("glm4_moe_lite", monkeypatch)
    kept = model.config.vocab_size // 2
    transform = HeadTransform(softcap=SOFTCAP, vocab_size=kept)
    monkeypatch.setattr(
        cross_entropy,
        "resolve_head_transform_spec",
        lambda model_class: types.SimpleNamespace(transform=lambda c: transform),
    )
    input_ids, labels = _batch(model)
    labels = torch.where(labels == -100, labels, labels % kept)
    with torch.no_grad():
        hidden = model.model(input_ids=input_ids).last_hidden_state
        reference = ForCausalLMLoss(transform.project(model.lm_head, hidden), labels, vocab_size=kept)
        fused = model(input_ids=input_ids, labels=labels)
        unfused = model(input_ids=input_ids, labels=labels, skip_logits=False)
    assert fused.logits is None and unfused.logits.shape[-1] == kept
    torch.testing.assert_close(fused.loss, reference)
    torch.testing.assert_close(unfused.loss, reference)


@pytest.mark.parametrize("packed", [False, True], ids=["plain", "packed"])
def test_nemotrons_fused_loss_is_its_heads_loss(monkeypatch, packed):
    """Its forward hands every kwarg to the loss too, and the packed row's marker must stop at the backbone."""
    apply_nemotron_h_patches()
    model = _tiny_fused_model("nemotron_h", monkeypatch)
    input_ids, labels = _batch(model)
    kwargs = {"use_cache": False}
    if packed:
        kwargs["seq_idx"] = torch.tensor([[0] * 5 + [1] * 7] * 2, dtype=torch.int32)
    with torch.no_grad():
        native = type(model).forward(model, input_ids=input_ids, labels=labels, **kwargs)
        fused = model(input_ids=input_ids, labels=labels, **kwargs)
    assert fused.logits is None, "the forward did not take the fused path"
    torch.testing.assert_close(fused.loss, native.loss)


def test_nemotrons_unfused_logits_stay_in_the_dtype_its_head_returns(monkeypatch):
    """Its head casts them to fp32, where a log-softmax runs on TRL's fp32 branch; the bf16 branch rounds log-probs."""
    model = _tiny_fused_model("nemotron_h", monkeypatch).to(torch.bfloat16).eval()
    input_ids, _ = _batch(model)
    with torch.no_grad():
        native = type(model).forward(model, input_ids=input_ids)
        unfused = model(input_ids=input_ids)
        model.forward = types.MethodType(cross_entropy.build_lce_forward(), model)
        uncast = model(input_ids=input_ids)
    assert native.logits.dtype == unfused.logits.dtype == torch.float32
    assert torch.equal(unfused.logits, native.logits)
    assert uncast.logits.dtype == torch.bfloat16, "the cast is not what keeps them in fp32"


def test_inklings_unfused_logits_are_its_heads_in_bf16(monkeypatch):
    """Its head casts the logits to fp32 before the softcap, which in bf16 would round."""
    apply_inkling2_patches()
    model = _tiny_fused_model("inkling2_loop", monkeypatch, final_logit_softcapping=SOFTCAP).to(torch.bfloat16).eval()
    input_ids, _ = _batch(model)
    with torch.no_grad():
        native = type(model).forward(model, input_ids=input_ids)
        unfused = model(input_ids=input_ids)
        model.forward = types.MethodType(cross_entropy.build_lce_forward(), model)
        uncast = model(input_ids=input_ids)
    assert native.logits.dtype == unfused.logits.dtype == torch.float32
    assert torch.equal(unfused.logits, native.logits)
    assert not torch.equal(uncast.logits.float(), native.logits), "the cast order is not what matches the head"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

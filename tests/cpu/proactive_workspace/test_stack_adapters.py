import pytest

torch = pytest.importorskip("torch")

from scripts.proactive_workspace.stack_adapters import stack_config, stack_weights  # noqa: E402

KEY = "base_model.model.model.layers.0.self_attn.q_proj.lora_{}.weight"
EXPERT = "base_model.model.model.layers.0.mlp.experts.gate_lora_A"


def adapter(seed):
    generator = torch.Generator().manual_seed(seed)
    return {
        KEY.format("A"): torch.randn(2, 5, generator=generator),
        KEY.format("B"): torch.randn(3, 2, generator=generator),
    }


def update(weights):
    return weights[KEY.format("B")] @ weights[KEY.format("A")]


def test_the_stacked_update_is_the_sum_of_the_two():
    first, second = adapter(0), adapter(1)
    stacked = stack_weights({**first, EXPERT: torch.ones(1)}, second, ["q_proj"])
    torch.testing.assert_close(update(stacked), update(first) + update(second))
    assert stacked[EXPERT].tolist() == [1.0]


def test_adapters_over_different_modules_are_refused():
    with pytest.raises(ValueError, match="different modules"):
        stack_weights(adapter(0), {}, ["q_proj"])


def test_the_stacked_config_keeps_the_scale_and_refuses_two_scales():
    first = {"r": 32, "lora_alpha": 64, "ep_expert_lora": {"r": 32}}
    stacked = stack_config(first, {"r": 32, "lora_alpha": 64})
    assert (stacked["r"], stacked["lora_alpha"], stacked["ep_expert_lora"]) == (64, 128, {"r": 32})
    with pytest.raises(ValueError, match="scale their updates differently"):
        stack_config(first, {"r": 32, "lora_alpha": 32})

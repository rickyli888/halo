"""eager_gqa matches transformers' gpt-oss eager attention (sinks, mask, grouped heads) without repeating K/V."""

import pytest
import torch
from torch import nn
from transformers.models.gpt_oss.modeling_gpt_oss import eager_attention_forward

from scripts.proactive_workspace.gqa_attention import eager_gqa_attention_forward


class Layer(nn.Module):
    def __init__(self, heads: int, kv_heads: int) -> None:
        super().__init__()
        self.num_key_value_groups = heads // kv_heads
        self.sinks = nn.Parameter(torch.linspace(-2.0, 2.0, heads))


@pytest.mark.parametrize(("heads", "kv_heads", "query_length"), [(8, 2, 5), (64, 8, 1), (4, 4, 3)])
def test_matches_eager_with_sinks_and_padding(heads, kv_heads, query_length):
    torch.manual_seed(0)
    batch, key_length, dim = 3, 7, 16
    layer = Layer(heads, kv_heads).eval()
    query = torch.randn(batch, heads, query_length, dim)
    key = torch.randn(batch, kv_heads, key_length, dim)
    value = torch.randn(batch, kv_heads, key_length, dim)
    mask = torch.zeros(batch, 1, query_length, key_length)
    mask[0, :, :, :2] = torch.finfo(torch.float32).min  # left padding on the first row
    expected, _ = eager_attention_forward(layer, query, key, value, mask, scaling=dim**-0.5)
    actual, weights = eager_gqa_attention_forward(layer, query, key, value, mask, scaling=dim**-0.5, s_aux=layer.sinks)
    assert weights is None
    assert actual.shape == expected.shape == (batch, query_length, heads, dim)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


def test_refuses_a_layer_without_sinks():
    layer = Layer(4, 2)
    tensor = torch.zeros(1, 4, 1, 8)
    with pytest.raises(ValueError, match="sinks"):
        eager_gqa_attention_forward(layer, tensor, tensor[:, :2], tensor[:, :2], None, scaling=1.0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

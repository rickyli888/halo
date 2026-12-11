#!/usr/bin/env python
"""Graphed backbone forwards replay the eager step: the same losses and adapter gradients, bit for bit, through
reentrant checkpointing, gradient accumulation, new positions, a second shape and a backbone that cannot be captured.

A frozen base with trainable low-rank adapters stands in for a LoRA run; its head and loss stay eager, as a model's do.
"""

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from halo.trainers.forward_graphs import ForwardGraphs
from tests.common.harness import gpu_test_main

HIDDEN, VOCAB, LAYERS, RANK, MAX_POSITIONS = 256, 512, 4, 8, 1024


class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.base = nn.Linear(HIDDEN, HIDDEN, bias=False).requires_grad_(False)
        self.lora_a = nn.Parameter(torch.randn(HIDDEN, RANK) * 0.02)
        self.lora_b = nn.Parameter(torch.randn(RANK, HIDDEN) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + torch.tanh(self.base(x) + x @ self.lora_a @ self.lora_b)


class _Backbone(nn.Module):
    def __init__(self, host_sync: bool):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, HIDDEN).requires_grad_(False)
        self.positions = nn.Embedding(MAX_POSITIONS, HIDDEN).requires_grad_(False)
        self.blocks = nn.ModuleList(_Block() for _ in range(LAYERS))
        self.host_sync = host_sync

    def forward(self, input_ids, attention_mask=None, position_ids=None, use_cache=False):
        hidden = self.embed(input_ids) + self.positions(position_ids)
        if attention_mask is not None:
            hidden = hidden * attention_mask[..., None].to(hidden.dtype)
        if self.host_sync and bool(hidden.isnan().any()):  # a host read, which no capture may hold
            hidden = hidden.nan_to_num()
        hidden = hidden.detach().requires_grad_()
        for block in self.blocks:
            hidden = checkpoint(block, hidden, use_reentrant=True)
        return {"last_hidden_state": hidden}


class _TinyLM(nn.Module):
    def __init__(self, host_sync: bool = False):
        super().__init__()
        self.model = _Backbone(host_sync)
        self.head = nn.Linear(HIDDEN, VOCAB, bias=False).requires_grad_(False)

    def forward(self, input_ids, labels, attention_mask, position_ids, num_items_in_batch):
        hidden = self.model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids)
        logits = self.head(hidden["last_hidden_state"]).float()
        return (
            nn.functional.cross_entropy(logits.flatten(0, 1), labels.flatten(), reduction="sum") / num_items_in_batch
        )


def _batch(seed: int, rows: int, seq: int, offset: int = 0) -> dict[str, torch.Tensor]:
    generator = torch.Generator(device="cuda").manual_seed(seed)
    return {
        "input_ids": torch.randint(0, VOCAB, (rows, seq), device="cuda", generator=generator),
        "labels": torch.randint(0, VOCAB, (rows, seq), device="cuda", generator=generator),
        "attention_mask": torch.ones(rows, seq, dtype=torch.long, device="cuda"),
        "position_ids": (torch.arange(seq, device="cuda") + offset).expand(rows, seq).contiguous(),
        "num_items_in_batch": torch.tensor(float(rows * seq), device="cuda"),
    }


def _window(model: nn.Module, batches: list[dict[str, torch.Tensor]]) -> tuple[list[float], list[torch.Tensor]]:
    """One optimizer window over ``batches``: per-batch losses and the accumulated adapter gradients."""
    model.zero_grad(set_to_none=True)
    losses = []
    for batch in batches:
        loss = model(**batch)
        (loss / len(batches)).backward()
        losses.append(loss.item())
    return losses, [p.grad.clone() for p in model.parameters() if p.requires_grad]


def _same(a: tuple[list[float], list[torch.Tensor]], b: tuple[list[float], list[torch.Tensor]]) -> bool:
    return a[0] == b[0] and all(torch.equal(x, y) for x, y in zip(a[1], b[1], strict=True))


def _twins(host_sync: bool = False) -> tuple[nn.Module, nn.Module, ForwardGraphs]:
    torch.manual_seed(0)
    eager = _TinyLM(host_sync).cuda().to(torch.bfloat16).train()
    graphed = _TinyLM(host_sync).cuda().to(torch.bfloat16).train()
    graphed.load_state_dict(eager.state_dict())
    graphs = ForwardGraphs(graphed.model, graphed.model.forward)
    graphed.model.forward = graphs
    return eager, graphed, graphs


def run(ctx) -> dict:
    checks, metrics = {}, {}
    eager, graphed, graphs = _twins()

    windows = [[_batch(seed, 2, 128)] for seed in range(4)] + [[_batch(10, 2, 128), _batch(11, 2, 128)]]
    for index, window in enumerate(windows):
        checks[f"window_{index}_matches_eager"] = _same(_window(graphed, window), _window(eager, window))
    checks["one_signature_captured"] = len(graphs._pairs) == 1

    shifted = [_batch(30, 2, 128, offset=7)]
    checks["new_positions_match_eager"] = _same(_window(graphed, shifted), _window(eager, shifted))
    checks["new_positions_drop_the_pair"] = not graphs._pairs
    checks["repeated_positions_match_eager"] = _same(_window(graphed, shifted), _window(eager, shifted))
    checks["repeated_positions_captured"] = len(graphs._pairs) == 1

    for seed, offset in ((40, 1), (41, 2), (42, 3)):
        _window(graphed, [_batch(seed, 2, 192, offset=offset)])
    for seed, seq in ((50, 32), (51, 64), (52, 96)):
        _window(graphed, [_batch(seed, 2, seq)])
    checks["batches_that_never_repeat_stay_eager"] = len(graphs._pairs) == 1

    padded = _batch(31, 2, 128)
    padded["attention_mask"][:, 100:] = 0
    checks["padded_mask_matches_eager"] = _same(_window(graphed, [padded]), _window(eager, [padded]))

    second = [_batch(20, 1, 256), _batch(21, 1, 256)]
    checks["second_shape_matches_eager"] = _same(_window(graphed, second), _window(eager, second))
    checks["cache_holds_two_signatures"] = len(graphs._pairs) == 2
    metrics["signatures_cached"] = len(graphs._pairs)

    graphed.eval()
    eager.eval()
    with torch.no_grad():
        checks["eval_runs_eagerly"] = torch.equal(graphed(**windows[0][0]), eager(**windows[0][0]))
    graphed.train()
    eager.train()

    eager_sync, graphed_sync, sync_graphs = _twins(host_sync=True)
    checks["uncapturable_backbone_falls_back_to_eager"] = _same(
        _window(graphed_sync, windows[0] * 2), _window(eager_sync, windows[0] * 2)
    )
    checks["uncapturable_signature_remembered"] = len(sync_graphs._failed) == 1 and not sync_graphs._pairs
    return {"checks": checks, "metrics": metrics}


main = gpu_test_main(exact_world_size=1, prefix="forward_graphs", partial_state=False)(run)

if __name__ == "__main__":
    main()

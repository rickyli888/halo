#!/usr/bin/env python
"""The relative flash attention (``halo/kernels/relative_flash_attention.py``) under Triton's interpreter in a fresh
process: its output and every gradient against an fp64 dense reference on packed, windowed and padded rows at small
tiles, tight enough that a reference off by one distance or without the sink fails; a tiny Inkling 2's first rows
launching only the binaries its warm-up compiled; and the layouts the kernel refuses, which FlexAttention takes."""

import pytest
import torch

from halo.kernels import relative_flash_attention as flash
from halo.models.attention.inkling2_relative_flex import uses_relative_flash
from tests.common.repo import probe_findings

_MARKER = "RELATIVE_FLASH_FINDINGS:"
_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.cpu.kernels.test_relative_flash_attention import {{check}}
print({_MARKER!r} + "|".join({{check}}()))
"""
_HEADS, _KV_HEADS, _HEAD_DIM = 4, 2, 32
# 43 tokens over 16-token tiles leave a tail tile, off the logits' 8-query rows; an extent of 16 leaves key tiles past
# every query's reach.
_LENGTH, _EXTENT, _RANK = 43, 16, 4
# Per banded call, so a warm-up that skips one kind of layer launches a binary of the other's tiles.
_SMALL_TILES = {
    False: flash.LaunchConfig(16, 16, 16, 32, 32, 16, warps=4, stages=1),
    True: flash.LaunchConfig(16, 16, 16, 16, 16, 16, warps=4, stages=1),
}
_TOLERANCE = 2e-2
# Per case: each row's document lengths, the sliding window, and whether the second row is left-padded.
_CASES = {
    "packed": ([[5, 20, 1, 17], [43]], None, False),
    "window": ([[43], [18, 25]], 10, False),
    "padded": ([[43], [43]], None, True),
}


def _use_small_tiles() -> None:
    flash.launch_config = lambda device, banded: _SMALL_TILES[banded]
    # The interpreter runs the kernels on CPU tensors, which the device predicate refuses.
    flash.is_tuned_device = lambda device: True


def _first_keys(packings: list[list[int]], window: int | None) -> torch.Tensor:
    index = torch.arange(_LENGTH)
    rows = []
    for lengths in packings:
        offsets = torch.tensor([0, *lengths]).cumsum(0)
        first = offsets[:-1].repeat_interleave(torch.tensor(lengths))
        rows.append(first if window is None else torch.maximum(first, index - (window - 1)))
    return torch.stack(rows).int()


def _leaves(seed: int = 0) -> tuple[list[torch.Tensor], torch.Tensor]:
    """Query, key, value, relative states and sinks as ``[B, S, H, width]`` leaves, the layout the projections emit,
    the ``[rank, extent]`` profiles, and an output gradient."""
    generator = torch.Generator().manual_seed(seed)
    widths = ((_HEADS, _HEAD_DIM, 1.0), (_KV_HEADS, _HEAD_DIM, 1.0), (_KV_HEADS, _HEAD_DIM, 1.0), (_HEADS, _RANK, 1.0),
              (_HEADS, 1, 3.0))  # fmt: skip
    leaves = [
        (torch.randn(2, _LENGTH, heads, width, generator=generator) * std).half().requires_grad_()
        for heads, width, std in widths
    ]
    leaves.append(torch.randn(_RANK, _EXTENT, generator=generator).half().requires_grad_())
    return leaves, torch.randn(2, _LENGTH, _HEADS, _HEAD_DIM, generator=generator).half()


def _views(leaves: list[torch.Tensor]) -> list:
    *projected, profiles = leaves
    query, key, value, states, sinks = (leaf.transpose(1, 2) for leaf in projected)
    return [query, key, value, flash.RelativeLogits(states, profiles), sinks.squeeze(-1)]


def _reference(
    query, key, value, relative_logits, sinks, first, valid, scale, *, shift: int = 0, with_sink: bool = True
):
    """The eager form: dense biased scores, out-of-reach keys at -inf, the sink as a zero-value column. ``shift`` reads
    each score's relative logit that many distances on, and ``with_sink=False`` drops the sink: the broken forms."""
    group = query.shape[1] // key.shape[1]
    key, value = (t.double().repeat_interleave(group, 1) for t in (key, value))
    index = torch.arange(_LENGTH)
    distance = index[:, None] - index[None, :]
    read = distance + shift
    bias = relative_logits.states.double() @ relative_logits.profiles.double()
    relative = bias.gather(-1, read.clamp(0, _EXTENT - 1).expand(*bias.shape[:2], -1, -1))
    scores = query.double() @ key.transpose(-1, -2) * scale
    scores = scores + torch.where((read >= 0) & (read < _EXTENT), relative, 0.0)
    reach = (distance >= 0) & (index[None, None, :] >= first[:, :, None].long()) & valid[:, None, :].bool()
    scores = scores.masked_fill(~reach[:, None], float("-inf"))
    if not with_sink:
        return (scores.softmax(-1).nan_to_num() @ value).transpose(1, 2)
    probs = torch.cat([scores, sinks.double()[..., None]], -1).softmax(-1)[..., :-1]
    return (probs @ value).transpose(1, 2)


def numerics_findings(**broken) -> list[str]:
    """Output and the query, key, value, relative-logit factor and sink gradients of every case against fp64 (in a broken
    form under ``broken``), each within ``_TOLERANCE`` relative error."""
    _use_small_tiles()
    scale = _HEAD_DIM**-0.5
    findings = []
    for case, (packings, window, left_padded) in _CASES.items():
        leaves, grad = _leaves()
        first = _first_keys(packings, window)
        valid = torch.ones(2, _LENGTH, dtype=torch.int32)
        if left_padded:
            valid[1, :7] = 0
        bounds = flash.build_row_bounds(first, valid)
        expected = _reference(*_views(leaves), first, valid, scale, **broken)
        expected.backward(grad.double())
        # Without the sink, the reference leaves the sinks no gradient.
        expected_grads = [torch.zeros_like(leaf) if leaf.grad is None else leaf.grad for leaf in leaves]
        expected_grads = [grad.double() for grad in expected_grads]
        for leaf in leaves:
            leaf.grad = None
        out = flash.relative_flash_attention(*_views(leaves), bounds, scale, banded=window is not None)
        out.backward(grad)
        names = ("out", "dq", "dk", "dv", "d_states", "d_sinks", "d_profiles")
        actuals = (out, *(leaf.grad for leaf in leaves))
        for name, actual, reference in zip(names, actuals, (expected, *expected_grads), strict=True):
            error = ((actual.double() - reference).norm() / reference.norm().clamp(min=1e-12)).item()
            if not error <= _TOLERANCE:
                findings.append(f"{case} {name}: relative error {error:.3g} over {_TOLERANCE}")
    return findings


def broken_reference_findings() -> list[str]:
    """A finding per broken reference the kernel still matches."""
    findings = []
    for broken in ({"shift": 1}, {"shift": -1}, {"with_sink": False}):
        if not numerics_findings(**broken):
            findings.append(f"the kernel matches the broken reference {broken}")
    return findings


def launch_key_findings() -> list[str]:
    """A tiny Inkling 2 and Inkling-2-Mini warmed at load launch only warmed binaries on their first rows: a packed
    row and a padded batch, training and scoring."""
    from halo.models.attention import inkling2_relative_flex  # noqa: PLC0415
    from halo.models.families.inkling2 import apply_inkling2_patches  # noqa: PLC0415
    from tests.common.inkling2 import excite_messages  # noqa: PLC0415
    from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model  # noqa: PLC0415
    from tests.common.triton_launch_keys import moved_arguments, recorded_launch_keys  # noqa: PLC0415

    _use_small_tiles()
    apply_inkling2_patches()
    inkling2_relative_flex.register_inkling2_relative_flex()
    kernels = (flash._forward_kernel, flash._delta_kernel, flash._key_values_kernel, flash._query_kernel)
    findings = []
    for family in ("inkling2_text", "inkling2_loop_text"):
        torch.manual_seed(0)
        model = tiny_family_model(TINY_MOE_FAMILIES[family])
        excite_messages(model)
        model = model.half()
        model.config._attn_implementation = inkling2_relative_flex.INKLING2_RELATIVE_FLEX
        with recorded_launch_keys(kernels) as launches:
            inkling2_relative_flex.warm_inkling2_relative_flex_kernels(
                model, dtype=torch.float16, device=torch.device("cpu")
            )
            warmed = {(name, str(key)): key for name, _names, key in launches}
            launches.clear()
            generator = torch.Generator().manual_seed(1)
            packed = torch.cat([torch.arange(n) for n in (20, 33, 11)]).unsqueeze(0)
            ids = torch.randint(3, model.config.vocab_size, (1, 64), generator=generator)
            model(input_ids=ids, position_ids=packed).logits.float().sum().backward()
            ids = torch.randint(3, model.config.vocab_size, (3, 29), generator=generator)
            mask = torch.ones(3, 29, dtype=torch.long)
            mask[1, 20:] = 0
            model(input_ids=ids, attention_mask=mask).logits.float().sum().backward()
            with torch.no_grad():
                model(input_ids=ids[:, :17])
        if not launches:
            findings.append(f"{family}: no row launched the kernels")
        for name, names, key in launches:
            if (name, str(key)) not in warmed:
                references = [reference for (kernel, _), reference in warmed.items() if kernel == name]
                moved = moved_arguments(names, key, references[0]) if references else ["every argument"]
                findings.append(f"{family} {name}: {moved} specialize apart from the warm-up")
    return sorted(set(findings))


@pytest.mark.parametrize("check", ("numerics_findings", "broken_reference_findings", "launch_key_findings"))
def test_interpreted_attention(check):
    assert probe_findings(_PROBE.format(check=check), _MARKER) == []


def _projected(batch: int, heads: int, width: int) -> torch.Tensor:
    """``[batch, heads, 8, width]`` fp16 in the layout the layers' projections emit, on the meta device."""
    return torch.empty(batch, 8, heads, width, dtype=torch.float16, device="meta").transpose(1, 2)


def _strided_last_axis(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.transpose(-1, -2).contiguous().transpose(-1, -2)


@pytest.mark.parametrize(
    ("case", "served"),
    [("projections", True), ("query", False), ("key", False), ("value", False), ("extent", False), ("grid", False)],
)
def test_the_kernel_refuses_layouts_its_tiles_do_not_read(monkeypatch, case, served):
    """A refused call runs FlexAttention: a last axis of non-unit stride, a relative extent off a multiple of 16, or
    more batch rows times heads than the launch grid's second axis holds."""
    monkeypatch.setattr(flash, "is_tuned_device", lambda device: True)
    batch = 65535 // _HEADS + 1 if case == "grid" else 2
    tensors = {
        "query": _projected(batch, _HEADS, _HEAD_DIM),
        "key": _projected(batch, _KV_HEADS, _HEAD_DIM),
        "value": _projected(batch, _KV_HEADS, _HEAD_DIM),
    }
    if case in tensors:
        tensors[case] = _strided_last_axis(tensors[case])
    extent = _EXTENT + 1 if case == "extent" else _EXTENT
    assert uses_relative_flash(*tensors.values(), extent) is served


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

#!/usr/bin/env python
"""Inkling 2 on ``inkling2_relative_flex``: the tiny model's logits and parameter gradients match the eager path on a
batch whose rows outrun the sliding window and the relative extent and one of which is left-padded, at 48 and at 300
tokens; a packed row of three documents scores each document as that document alone, in its logits and its gradients;
the tiny Inkling-2-Mini, whose looped layers run three times, does both at 48 tokens;
one Inkling-2-Small attention call at 8,192 tokens runs forward and backward faster and in less memory than eager on
FlexAttention and faster still on the relative flash kernel; at 2,048 tokens both kernels' bf16 output and gradients
are no further from the fp64 eager attention's than the bf16 eager attention's; at Inkling-2-Mini's shape, on a batch
holding a packed row (with a one-token document) and right- and left-padded rows, full and windowed, the flash kernel's
bf16 output and gradients are as close to fp64 as FlexAttention's; a full layer of unpacked rows, its far field on FA4,
is as close to fp64 as the relative flash kernel alone, repeats bit for bit and replays from a CUDA graph; and a tiny
bf16 Inkling-2-Mini warmed at load compiles no flash binary on its first rows."""

import os
import time
from unittest import mock

import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling

from halo.kernels import relative_flash_attention as flash
from halo.models.attention import inkling2_relative_flex as relative_flex
from halo.models.attention.inkling2_relative_flex import (
    INKLING2_RELATIVE_FLEX,
    inkling2_relative_flex_attention,
    register_inkling2_relative_flex,
    warm_inkling2_relative_flex_kernels,
)
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import excite_messages
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

DEV = "cuda"
# Past the tiny config's 16-token window and relative extent.
LENGTH = 48
# Past FlexAttention's 128-token tile, where a row's block mask has partial, full and empty blocks.
SEVERAL_TILES = 300
DOCUMENTS = (20, 33, 11)
# Past the window and the relative extent, over several flash tiles; a packed row holds a one-token document.
MINI_LENGTH = 2304
MINI_DOCUMENTS = (700, 1, 1100, 503)
# Past the relative extent by more than a tile and off the tile edge, so the far field holds full and partial tiles.
FAR_FIELD_LENGTH = 2600
TOLERANCE = 2e-4


def _model(family: str = "inkling2_text"):
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES[family])
    excite_messages(model)
    return model.to(DEV)


def _use(model, attn_implementation: str) -> None:
    model.config._attn_implementation = attn_implementation


def _forward_backward(model, input_ids, **kwargs):
    model.zero_grad(set_to_none=True)
    logits = model(input_ids=input_ids, use_cache=False, **kwargs).logits
    mask = kwargs.get("attention_mask")
    weights = torch.ones_like(logits[..., 0]) if mask is None else mask.to(logits.dtype)
    (logits.float().square().mean(-1) * weights).sum().backward()
    grads = {name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None}
    return logits.detach(), grads


def _max_gap(a: dict, b: dict) -> tuple[str, float]:
    assert a.keys() == b.keys(), sorted(a.keys() ^ b.keys())
    gaps = {name: ((a[name] - b[name]).abs().max() / b[name].abs().max().clamp(min=1e-6)).item() for name in a}
    worst = max(gaps, key=gaps.get)
    return worst, gaps[worst]


def check_matches_eager(length: int = LENGTH, family: str = "inkling2_text") -> None:
    model = _model(family)
    generator = torch.Generator(device=DEV).manual_seed(1)
    input_ids = torch.randint(3, model.config.vocab_size, (2, length), device=DEV, generator=generator)
    attention_mask = torch.ones_like(input_ids)
    attention_mask[1, :7] = 0
    _use(model, "eager")
    eager_logits, eager_grads = _forward_backward(model, input_ids, attention_mask=attention_mask)
    _use(model, INKLING2_RELATIVE_FLEX)
    flex_logits, flex_grads = _forward_backward(model, input_ids, attention_mask=attention_mask)
    real = attention_mask.bool()
    gap = ((flex_logits - eager_logits)[real].abs().max() / eager_logits[real].abs().max()).item()
    name, grad_gap = _max_gap(flex_grads, eager_grads)
    log(f"  logits gap {gap:.2e}, worst gradient gap {grad_gap:.2e} ({name})")
    assert gap < TOLERANCE, f"logits differ from eager by {gap:.2e}"
    assert grad_gap < TOLERANCE, f"{name} gradient differs from eager by {grad_gap:.2e}"


def check_packed_documents_stay_apart(family: str = "inkling2_text") -> None:
    model = _model(family)
    _use(model, INKLING2_RELATIVE_FLEX)
    generator = torch.Generator(device=DEV).manual_seed(2)
    documents = [torch.randint(3, model.config.vocab_size, (1, n), device=DEV, generator=generator) for n in DOCUMENTS]
    position_ids = torch.cat([torch.arange(n, device=DEV) for n in DOCUMENTS]).unsqueeze(0)
    packed_logits, packed_grads = _forward_backward(model, torch.cat(documents, dim=1), position_ids=position_ids)

    alone_logits, alone_grads = [], {}
    for document in documents:
        logits, grads = _forward_backward(model, document)
        alone_logits.append(logits)
        for name, grad in grads.items():
            alone_grads[name] = alone_grads.get(name, 0) + grad
    alone = torch.cat(alone_logits, dim=1)
    gap = ((packed_logits - alone).abs().max() / alone.abs().max()).item()
    name, grad_gap = _max_gap(packed_grads, alone_grads)
    log(f"  packed vs alone: logits gap {gap:.2e}, worst gradient gap {grad_gap:.2e} ({name})")
    assert gap < TOLERANCE, f"a packed document's logits differ from the document alone by {gap:.2e}"
    assert grad_gap < TOLERANCE, (
        f"{name} gradient of the packed row differs from the documents alone by {grad_gap:.2e}"
    )


class _Layer(torch.nn.Module):
    num_key_value_groups = 6
    training = True


def _relative_logits(relative: torch.Tensor) -> flash.RelativeLogits:
    """Full-rank ``[B, H, Q, extent]`` logits as factors: the states are the logits, the profiles the identity."""
    extent = relative.shape[-1]
    return flash.RelativeLogits(relative, torch.eye(extent, device=relative.device, dtype=relative.dtype))


def _eager_attention(query, key, value, relative, sinks) -> torch.Tensor:
    """The eager path of one full-attention call: the dense relative bias gathered per distance, under a causal
    mask. Returns ``[B, Q, H, D]``."""
    length, extent = query.shape[2], relative.shape[-1]
    positions = torch.arange(length, device=query.device)
    distance = positions[:, None] - positions[None, :]
    index = distance.clamp(0, extent - 1)[None, None].expand(1, query.shape[1], -1, -1)
    bias = relative.gather(-1, index).masked_fill((distance < 0) | (distance >= extent), 0.0)
    causal = torch.full((length, length), float("-inf"), device=query.device, dtype=query.dtype).triu(1)[None, None]
    out, _ = inkling2_modeling.eager_attention_forward(
        _Layer(), query, key, value, causal, scaling=query.shape[-1] ** -0.5, position_bias=bias, sinks=sinks
    )
    return out


def _toolkit_attention(flash: bool):
    """``inkling2_relative_flex`` on FlexAttention or, in 16 bits, the relative flash kernel."""

    def attention(query, key, value, relative, sinks) -> torch.Tensor:
        with mock.patch.dict(os.environ, {"HALO_INKLING2_RELATIVE_FLASH": str(int(flash))}):
            out, _ = inkling2_relative_flex_attention(
                _Layer(),
                query,
                key,
                value,
                None,
                scaling=query.shape[-1] ** -0.5,
                position_bias=_relative_logits(relative),
                sinks=sinks,
            )
        return out

    return attention


def _time_and_peak(fn) -> tuple[float, float]:
    fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    start = time.perf_counter()
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / 3 * 1e3, (torch.cuda.max_memory_allocated() - base) / 2**30


def check_speed_and_memory() -> None:
    """One full-attention call at Inkling-2-Small's shape: 48 query and 8 KV heads of 128, relative extent 1024, a
    sink per query; bf16, forward and backward."""
    heads, kv_heads, head_dim, extent, length = 48, 8, 128, 1024, 8192
    generator = torch.Generator(device=DEV).manual_seed(3)

    def tensor(*shape):
        return torch.randn(*shape, device=DEV, dtype=torch.bfloat16, generator=generator).requires_grad_()

    q, k, v = (
        tensor(1, heads, length, head_dim),
        tensor(1, kv_heads, length, head_dim),
        tensor(1, kv_heads, length, head_dim),
    )
    rel = tensor(1, heads, length, extent)
    sinks = tensor(1, heads, length, 1)
    positions = torch.arange(length, device=DEV)
    causal = torch.full((length, length), float("-inf"), device=DEV, dtype=torch.bfloat16).triu(1)[None, None]
    layer = _Layer()

    def eager():
        distance = positions[:, None] - positions[None, :]
        index = distance.clamp(0, extent - 1)[None, None].expand(1, heads, -1, -1)
        bias = rel.gather(-1, index).masked_fill((distance < 0) | (distance >= extent), 0.0)
        out, _ = inkling2_modeling.eager_attention_forward(
            layer, q, k, v, causal, scaling=head_dim**-0.5, position_bias=bias, sinks=sinks
        )
        out.float().square().mean().backward()

    def toolkit(flash: bool):
        def step():
            _toolkit_attention(flash)(q, k, v, rel, sinks).float().square().mean().backward()

        return step

    times = {}
    for name, fn in (("eager", eager), ("flex", toolkit(False)), ("flash", toolkit(True))):
        times[name] = _time_and_peak(fn)
        q.grad = k.grad = v.grad = rel.grad = sinks.grad = None
    log(
        "  8,192 tokens fwd+bwd: "
        + ", ".join(f"{name} {ms:.1f} ms / {peak:.1f} GiB peak" for name, (ms, peak) in times.items())
    )
    assert times["flex"][0] < times["eager"][0], "flex is slower than eager"
    assert times["flex"][1] < times["eager"][1], "flex peaks above eager"
    assert times["flash"][0] < times["flex"][0], "the relative flash kernel is slower than flex"
    assert times["flash"][1] < times["eager"][1], "the relative flash kernel peaks above eager"


def check_bf16_against_fp64() -> None:
    """One full-attention call at Inkling-2-Small's head shape (48 query and 8 KV heads of 128, relative extent 1024),
    2,048 tokens. The bf16 flex call takes ``_KERNEL_OPTIONS`` and the bf16 flash call the relative flash kernel,
    neither of which the fp32 tiny model reaches."""
    heads, kv_heads, head_dim, extent, length = 48, 8, 128, 1024, 2048
    generator = torch.Generator(device=DEV).manual_seed(4)
    shapes = {
        "query": (1, heads, length, head_dim),
        "key": (1, kv_heads, length, head_dim),
        "value": (1, kv_heads, length, head_dim),
        "relative": (1, heads, length, extent),
        "sinks": (1, heads, length, 1),
    }
    reference_inputs = {
        name: torch.randn(*shape, device=DEV, dtype=torch.float64, generator=generator)
        for name, shape in shapes.items()
    }

    def output_and_gradients(attention, dtype: torch.dtype) -> dict[str, torch.Tensor]:
        inputs = {name: tensor.to(dtype).detach().requires_grad_() for name, tensor in reference_inputs.items()}
        out = attention(**inputs)
        out.double().square().mean().backward()
        return {"output": out.detach().double(), **{name: tensor.grad.double() for name, tensor in inputs.items()}}

    reference = output_and_gradients(_eager_attention, torch.float64)
    errors = {}
    kernels = (("eager", _eager_attention), ("flex", _toolkit_attention(False)), ("flash", _toolkit_attention(True)))
    for label, attention in kernels:
        got = output_and_gradients(attention, torch.bfloat16)
        errors[label] = {
            name: ((got[name] - reference[name]).norm() / reference[name].norm()).item() for name in reference
        }
        del got
    for name in reference:
        log(f"  bf16 vs fp64, {name}: " + ", ".join(f"{label} {errors[label][name]:.2e}" for label, _ in kernels))
    assert all(torch.isfinite(tensor).all() for tensor in reference.values()), "premise: a finite reference"
    gradients = [name for name in reference if name != "output"]
    eager_error = sum(errors["eager"][name] for name in gradients)
    for label in ("flex", "flash"):
        error = sum(errors[label][name] for name in gradients)
        assert error <= eager_error, (
            f"{label} gradients are further from fp64 than eager's: summed relative error {error:.2e} against "
            f"{eager_error:.2e}"
        )
        assert errors[label]["output"] <= errors["eager"]["output"], (
            f"{label} output is further from fp64 than eager's"
        )


class _MiniLayer(torch.nn.Module):
    num_key_value_groups = 3
    training = True


def _mini_batch() -> tuple[torch.Tensor, torch.Tensor]:
    """Three rows of ``MINI_LENGTH`` tokens: four packed documents (one of a single token), a right-padded row and a
    left-padded one whose positions start at its first real token. Returns ``position_ids`` and the padding mask."""
    positions = torch.arange(MINI_LENGTH, device=DEV).repeat(3, 1)
    positions[0] = torch.cat([torch.arange(n, device=DEV) for n in MINI_DOCUMENTS])
    mask = torch.ones(3, MINI_LENGTH, dtype=torch.long, device=DEV)
    mask[1, MINI_LENGTH - 300 :] = 0
    mask[2, :300] = 0
    positions[2] = (mask[2].cumsum(0) - 1).clamp(min=0)
    return positions, mask


def _dense_reach(positions: torch.Tensor, mask: torch.Tensor, window: int | None) -> torch.Tensor:
    """``[B, 1, S, S]`` additive mask: a query reaches the valid keys of its document up to itself, within the
    window."""
    index = torch.arange(positions.shape[1], device=DEV)
    starts = torch.where(positions == 0, index, 0).cummax(dim=-1).values
    distance = index[:, None] - index[None, :]
    reach = (distance >= 0) & (index[None, None, :] >= starts[:, :, None]) & mask.bool()[:, None, :]
    if window is not None:
        reach &= distance < window
    zeros = torch.zeros(reach.shape, dtype=torch.float64, device=DEV)
    return zeros.masked_fill(~reach, float("-inf"))[:, None]


def check_mini_batch_against_fp64(window: int | None) -> None:
    """Inkling-2-Mini's attention shape (24 query and 8 KV heads of 128, relative extent 1024), bf16 inputs from
    projection-layout leaves; the loss weights only real query rows."""
    heads, kv_heads, head_dim, extent = 24, 8, 128, 1024
    positions, mask = _mini_batch()
    generator = torch.Generator(device=DEV).manual_seed(5)
    widths = {
        "query": (heads, head_dim),
        "key": (kv_heads, head_dim),
        "value": (kv_heads, head_dim),
        "relative": (heads, extent),
        "sinks": (heads, 1),
    }
    states = {
        name: torch.randn(3, MINI_LENGTH, *shape, device=DEV, dtype=torch.float64, generator=generator)
        .bfloat16()
        .double()
        for name, shape in widths.items()
    }
    grad = torch.randn(3, MINI_LENGTH, heads, head_dim, device=DEV, dtype=torch.float64, generator=generator)
    grad = grad * mask[:, :, None, None]
    reach = _dense_reach(positions, mask, window)

    def eager(query, key, value, relative, sinks):
        index = torch.arange(MINI_LENGTH, device=DEV)
        distance = index[:, None] - index[None, :]
        gathered = relative.gather(-1, distance.clamp(0, extent - 1)[None, None].expand(3, heads, -1, -1))
        bias = gathered.masked_fill((distance < 0) | (distance >= extent), 0.0)
        out, _ = inkling2_modeling.eager_attention_forward(
            _MiniLayer(), query, key, value, reach, scaling=head_dim**-0.5, position_bias=bias, sinks=sinks
        )
        return out

    def toolkit(flash_on: bool):
        def attention(query, key, value, relative, sinks):
            with mock.patch.dict(os.environ, {"HALO_INKLING2_RELATIVE_FLASH": str(int(flash_on))}):
                out, _ = inkling2_relative_flex_attention(
                    _MiniLayer(), query, key, value, mask, scaling=head_dim**-0.5, sliding_window=window,
                    position_bias=_relative_logits(relative), sinks=sinks, position_ids=positions,
                )  # fmt: skip
            return out

        return attention

    def output_and_gradients(attention, dtype: torch.dtype) -> dict[str, torch.Tensor]:
        leaves = {name: state.detach().to(dtype).requires_grad_() for name, state in states.items()}
        views = {name: leaf.transpose(1, 2) for name, leaf in leaves.items()}
        out = attention(**views)
        (out.double() * grad).sum().backward()
        real = mask.bool()[:, :, None, None]
        return {"output": (out.detach().double() * real), **{n: leaf.grad.double() for n, leaf in leaves.items()}}

    reference = output_and_gradients(eager, torch.float64)
    errors = {}
    for label, flash_on in (("flex", False), ("flash", True)):
        values = output_and_gradients(toolkit(flash_on), torch.bfloat16)
        errors[label] = {
            name: ((values[name] - reference[name]).norm() / reference[name].norm()).item() for name in reference
        }
        del values
    for name in errors["flash"]:
        log(f"  window {window}, {name}: flash {errors['flash'][name]:.2e}, flex {errors['flex'][name]:.2e}")
    for name, error in errors["flash"].items():
        assert error <= 1.2 * errors["flex"][name], (
            f"flash {name} is further from fp64 than FlexAttention's: {error:.2e} against {errors['flex'][name]:.2e}"
        )


def _far_field_states(batch: int, length: int, seed: int) -> dict[str, torch.Tensor]:
    """Mini's attention shapes in the projections' ``[B, S, H, W]`` layout, bf16-representable fp64."""
    generator = torch.Generator(device=DEV).manual_seed(seed)
    widths = {"query": (24, 128), "key": (8, 128), "value": (8, 128), "relative": (24, 1024), "sinks": (24, 1)}
    return {
        name: torch.randn(batch, length, *shape, device=DEV, dtype=torch.float64, generator=generator)
        .bfloat16()
        .double()
        for name, shape in widths.items()
    }


def _full_layer_call(far_field: bool):
    """A full layer's call on rows that each hold one document, with or without the far field on FA4."""

    def attention(query, key, value, relative, sinks):
        with mock.patch.dict(os.environ, {"HALO_INKLING2_FAR_FIELD_FLASH": str(int(far_field))}):
            out, _ = inkling2_relative_flex_attention(
                _MiniLayer(),
                query,
                key,
                value,
                None,
                scaling=128**-0.5,
                position_bias=_relative_logits(relative),
                sinks=sinks,
            )
        return out

    return attention


def _outputs_and_grads(attention, states, grad, dtype: torch.dtype) -> dict[str, torch.Tensor]:
    leaves = {name: state.detach().to(dtype).requires_grad_() for name, state in states.items()}
    out = attention(**{name: leaf.transpose(1, 2) for name, leaf in leaves.items()})
    (out.double() * grad).sum().backward()
    return {"output": out.detach().double(), **{name: leaf.grad.double() for name, leaf in leaves.items()}}


def check_far_field_split_against_fp64() -> None:
    """Two unpacked rows past the relative extent at Mini's shape, full attention: the split runs, and its bf16 output
    and gradients (the relative logits' and the sinks' among them) are as close to fp64 eager as the relative flash
    kernel's over the whole row, and a second backward repeats the first bit for bit."""
    batch, length, extent = 2, FAR_FIELD_LENGTH, 1024
    states = _far_field_states(batch, length, seed=7)
    grad = torch.randn(batch, length, 24, 128, device=DEV, dtype=torch.float64,
                       generator=torch.Generator(device=DEV).manual_seed(8))  # fmt: skip

    def eager(query, key, value, relative, sinks):
        index = torch.arange(length, device=DEV)
        distance = index[:, None] - index[None, :]
        gathered = relative.gather(-1, distance.clamp(0, extent - 1)[None, None].expand(batch, 24, -1, -1))
        bias = gathered.masked_fill((distance < 0) | (distance >= extent), 0.0)
        causal = torch.zeros(length, length, device=DEV, dtype=query.dtype).masked_fill(distance < 0, float("-inf"))
        out, _ = inkling2_modeling.eager_attention_forward(
            _MiniLayer(), query, key, value, causal[None, None], scaling=128**-0.5, position_bias=bias, sinks=sinks
        )
        return out

    reference = _outputs_and_grads(eager, states, grad, torch.float64)
    split = relative_flex.split_relative_flash_attention
    with mock.patch.object(relative_flex, "split_relative_flash_attention", wraps=split) as split_calls:
        on = _outputs_and_grads(_full_layer_call(True), states, grad, torch.bfloat16)
        again = _outputs_and_grads(_full_layer_call(True), states, grad, torch.bfloat16)
        off = _outputs_and_grads(_full_layer_call(False), states, grad, torch.bfloat16)
    assert split_calls.call_count == 2, f"premise: the split runs with the switch on only, {split_calls.call_count}"
    for name in reference:
        error_on = ((on[name] - reference[name]).norm() / reference[name].norm()).item()
        error_off = ((off[name] - reference[name]).norm() / reference[name].norm()).item()
        log(f"  {name}: far field on FA4 {error_on:.2e}, relative flash alone {error_off:.2e} against fp64")
        assert error_on <= 1.2 * error_off, (
            f"the split's {name} is further from fp64 than the relative flash kernel's: {error_on:.2e} against "
            f"{error_off:.2e}"
        )
        assert torch.equal(on[name], again[name]), f"the split's {name} differs between two identical runs"


def check_far_field_split_replays_from_cuda_graph() -> None:
    """A captured forward and backward of the split, replayed on new inputs, equals the eager call on them."""
    states = _far_field_states(1, FAR_FIELD_LENGTH, seed=9)
    leaves = {name: state.bfloat16().requires_grad_() for name, state in states.items()}
    grad = torch.randn(1, FAR_FIELD_LENGTH, 24, 128, device=DEV, dtype=torch.bfloat16)
    attention = _full_layer_call(True)

    def step() -> list[torch.Tensor]:
        for leaf in leaves.values():
            leaf.grad = None
        out = attention(**{name: leaf.transpose(1, 2) for name, leaf in leaves.items()})
        out.backward(grad)
        return [out.detach(), *(leaf.grad for leaf in leaves.values())]

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        step()  # compiles outside the capture
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = step()
    fresh = _far_field_states(1, FAR_FIELD_LENGTH, seed=10)
    with torch.no_grad():
        for name, leaf in leaves.items():
            leaf.copy_(fresh[name])
        grad.copy_(torch.randn_like(grad))
    graph.replay()
    replayed = [t.clone() for t in captured]
    eager = step()
    for index, (a, b) in enumerate(zip(replayed, eager, strict=True)):
        assert torch.equal(a, b), f"replayed tensor {index} differs from the eager call"
    log("  the captured split replays the eager call bit for bit")


def _compiled_binaries() -> int:
    kernels = (flash._forward_kernel, flash._delta_kernel, flash._key_values_kernel, flash._query_kernel)
    return sum(len(caches[0]) for kernel in kernels for caches in kernel.device_caches.values())


def check_warmup_covers_every_layer() -> None:
    """A tiny bf16 Inkling-2-Mini, whose sliding and full layers share heads, widths and relative extent and differ in
    the window that picks the backward's tiles: after the warm-up, a packed row, a row within the extent, a
    padded batch and a scoring pass compile no flash binary."""
    model = _model("inkling2_loop_text").bfloat16()
    _use(model, INKLING2_RELATIVE_FLEX)
    warm_inkling2_relative_flex_kernels(model, dtype=torch.bfloat16)
    warmed = _compiled_binaries()
    generator = torch.Generator(device=DEV).manual_seed(6)
    position_ids = torch.cat([torch.arange(n, device=DEV) for n in DOCUMENTS]).unsqueeze(0)
    input_ids = torch.randint(3, model.config.vocab_size, (1, sum(DOCUMENTS)), device=DEV, generator=generator)
    _forward_backward(model, input_ids, position_ids=position_ids)
    _forward_backward(model, input_ids[:, :12])
    input_ids = torch.randint(3, model.config.vocab_size, (3, LENGTH + 5), device=DEV, generator=generator)
    attention_mask = torch.ones_like(input_ids)
    attention_mask[1, -9:] = 0
    _forward_backward(model, input_ids, attention_mask=attention_mask)
    with torch.no_grad():
        model(input_ids=input_ids[:, :LENGTH], use_cache=False)
    log(f"  flash binaries: {warmed} after the warm-up, {_compiled_binaries()} after the first rows")
    assert warmed > 0, "premise: the warm-up compiles the flash kernels"
    assert _compiled_binaries() == warmed, "the first rows compiled a flash binary the warm-up did not"


@gpu_test_main(exact_world_size=1, prefix="inkling2_relative_flex", partial_state=False)
def run(ctx) -> dict:
    apply_inkling2_patches()
    register_inkling2_relative_flex()
    checks: dict[str, bool] = {}
    record_check(checks, "matches_eager", check_matches_eager)
    record_check(checks, "matches_eager_over_several_tiles", lambda: check_matches_eager(SEVERAL_TILES))
    record_check(checks, "packed_documents_stay_apart", check_packed_documents_stay_apart)
    record_check(checks, "mini_matches_eager", lambda: check_matches_eager(family="inkling2_loop_text"))
    record_check(
        checks, "mini_packed_documents_stay_apart", lambda: check_packed_documents_stay_apart("inkling2_loop_text")
    )
    record_check(checks, "speed_and_memory", check_speed_and_memory)
    record_check(checks, "bf16_against_fp64", check_bf16_against_fp64)
    record_check(checks, "mini_batch_against_fp64", lambda: check_mini_batch_against_fp64(None))
    record_check(checks, "mini_windowed_batch_against_fp64", lambda: check_mini_batch_against_fp64(1024))
    record_check(checks, "far_field_split_against_fp64", check_far_field_split_against_fp64)
    record_check(checks, "far_field_split_replays_from_cuda_graph", check_far_field_split_replays_from_cuda_graph)
    record_check(checks, "warmup_covers_every_layer", check_warmup_covers_every_layer)
    return {"checks": checks}


if __name__ == "__main__":
    run()

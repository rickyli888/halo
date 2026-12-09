#!/usr/bin/env python
"""The wide-head attention on Gemma 4's 512-wide global layers: at the real shape, unpacked and packed over several
backward chunks, output and input gradients within 1.5x mem-efficient SDPA's error against fp64; which calls the
sdpa_flex_sliding dispatch hands it; and a warmed bf16 Gemma 4 within SDPA's noise floor with no compile after the
warm-up. The kernel is off by default, so every check runs under ``HALO_WIDE_HEAD_FLASH=1``."""

from unittest.mock import patch

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import Gemma4ForCausalLM, Gemma4TextConfig

from halo.kernels import wide_head_attention
from halo.models.attention import sdpa_flex_sliding
from halo.models.attention.backend_setup import patch_sdpa_for_wide_heads
from halo.models.attention.sdpa_flex_sliding import register_flex_sliding_attention, warm_flex_sliding_kernels
from tests.common.attention_stubs import causal_attention
from tests.common.harness import gpu_test_main, record_check
from tests.common.models import TINY_GEMMA4_WIDE_HEAD_CONFIG
from tests.common.numerics import fro_rel_err

HEADS, KV_HEADS, DIM = 16, 2, 512
# Per batch row, document lengths: one causal row, and two packed rows with documents across the backward's chunks.
ROWS = ([2048],)
PACKED_ROWS = ([700, 1, 1300, 47], [1024, 1024])
KERNELS = (wide_head_attention._forward_kernel, wide_head_attention._score_gradients_kernel)


def _counting(function, calls: list):
    """Proof the path under test ran: a silent fallback to SDPA would still match the reference."""
    return lambda *args, **kwargs: calls.append(1) or function(*args, **kwargs)


def _rms_normed(*shape, generator) -> torch.Tensor:
    x = torch.randn(*shape, device="cuda", generator=generator)
    return (x * x.pow(2).mean(-1, keepdim=True).rsqrt()).bfloat16().requires_grad_()


def _document_mask(rows: list[list[int]]) -> torch.Tensor:
    masks = []
    for lengths in rows:
        document = torch.cat([torch.full((n,), i) for i, n in enumerate(lengths)]).cuda()
        position = torch.arange(document.numel(), device="cuda")
        masks.append((document[:, None] == document[None]) & (position[None] <= position[:, None]))
    return torch.stack(masks)[:, None]


def _errors(out, grads, expected, expected_grads) -> list[float]:
    return [fro_rel_err(out, expected)] + [fro_rel_err(g, e) for g, e in zip(grads, expected_grads, strict=True)]


def test_real_shapes_match_fp64_no_worse_than_mem_efficient(rows: list[list[int]], packed: bool):
    """Gemma 4's global call (16 query / 2 KV heads, scaling 1.0, RMS-normed heads): one unmasked causal row, or packed
    rows under a document mask with the backward cut into 512-token chunks."""
    batch, seq = len(rows), sum(rows[0])
    generator = torch.Generator(device="cuda").manual_seed(seq * batch)
    q = _rms_normed(batch, HEADS, seq, DIM, generator=generator)
    k = _rms_normed(batch, KV_HEADS, seq, DIM, generator=generator)
    v = _rms_normed(batch, KV_HEADS, seq, DIM, generator=generator)
    grad = torch.randn(batch, seq, HEADS, DIM, device="cuda", generator=generator).bfloat16()
    mask = _document_mask(rows)

    q64, k64, v64 = (t.detach().double().requires_grad_() for t in (q, k, v))
    scores = q64 @ k64.repeat_interleave(HEADS // KV_HEADS, 1).transpose(-1, -2)
    expected = torch.softmax(scores.masked_fill(~mask, float("-inf")), -1) @ v64.repeat_interleave(
        HEADS // KV_HEADS, 1
    )
    expected = expected.transpose(1, 2)
    expected.backward(grad.double())
    expected_grads = (q64.grad, k64.grad, v64.grad)

    calls = []
    chunk_bytes = batch * HEADS * seq * 512 * wide_head_attention._BACKWARD_BYTES_PER_SCORE
    with (
        patch.object(wide_head_attention, "BACKWARD_SCORE_BUDGET_BYTES", chunk_bytes),
        patch.object(
            sdpa_flex_sliding, "wide_head_attention", _counting(wide_head_attention.wide_head_attention, calls)
        ),
    ):
        out, _ = sdpa_flex_sliding.flex_sliding_attention(
            causal_attention(HEADS, KV_HEADS, DIM), q, k, v, mask if packed else None, scaling=1.0
        )
        out.backward(grad)
    assert calls == [1], "the call must take the wide-head kernel"
    wide = _errors(out, (q.grad, k.grad, v.grad), expected, expected_grads)

    q2, k2, v2 = (t.detach().clone().requires_grad_() for t in (q, k, v))
    with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
        ref = torch.nn.functional.scaled_dot_product_attention(
            q2,
            k2.repeat_interleave(HEADS // KV_HEADS, 1),
            v2.repeat_interleave(HEADS // KV_HEADS, 1),
            attn_mask=mask,
            scale=1.0,
        ).transpose(1, 2)
    ref.backward(grad)
    floor = _errors(ref, (q2.grad, k2.grad, v2.grad), expected, expected_grads)
    for label, got, sdpa in zip(("output", "dq", "dk", "dv"), wide, floor, strict=True):
        assert got <= 1.5 * sdpa, f"{label}: wide-head {got:.2e} against mem-efficient SDPA's {sdpa:.2e}"


def test_the_dispatch_takes_exactly_the_calls_it_serves():
    """Unmasked causal and document-causal calls, fp32 under bf16 autocast included, run the kernel; a padded row, fp32
    outside autocast, a cross-attention call, a query strided along its head dimension, which the kernel reads as
    contiguous, and ``HALO_WIDE_HEAD_FLASH=0`` do not."""
    seq = 300
    generator = torch.Generator(device="cuda").manual_seed(0)
    q = _rms_normed(2, 4, seq, DIM, generator=generator)
    k = _rms_normed(2, 1, seq, DIM, generator=generator)
    padded = _document_mask([[seq], [seq]]).clone()
    padded[1, :, :, :40] = False
    module = causal_attention(4, 1, DIM)
    cases = [
        ("causal", (q, k, k, None), {}, True),
        ("packed", (q, k, k, _document_mask([[100, 200], [seq]])), {}, True),
        ("fp32 under autocast", (q.float(), k.float(), k, None), {"autocast": True}, True),
        ("padded", (q, k, k, padded), {}, False),
        ("fp32", (q.float(), k.float(), k.float(), None), {}, False),
        ("cross-attention", (q[:, :, :8], k, k, None), {}, False),
        ("strided head dimension", (q.transpose(-1, -2).contiguous().transpose(-1, -2), k, k, None), {}, False),
        ("switched off", (q, k, k, None), {"off": True}, False),
    ]
    for label, inputs, options, served in cases:
        calls = []
        with (
            patch.object(
                sdpa_flex_sliding, "wide_head_attention", _counting(wide_head_attention.wide_head_attention, calls)
            ),
            patch.dict("os.environ", {"HALO_WIDE_HEAD_FLASH": "0" if options.get("off") else "1"}),
            torch.autocast("cuda", dtype=torch.bfloat16, enabled=options.get("autocast", False)),
        ):
            sdpa_flex_sliding.flex_sliding_attention(module, *inputs, scaling=1.0)
        assert calls == ([1] if served else []), f"{label}: {len(calls)} wide-head calls"


def _gemma4(attn: str) -> Gemma4ForCausalLM:
    config = Gemma4TextConfig(**TINY_GEMMA4_WIDE_HEAD_CONFIG, layer_types=["sliding_attention", "full_attention"])
    config._attn_implementation = attn
    return Gemma4ForCausalLM(config).cuda()


def _loss_and_grads(model, ids, position_ids):
    model.zero_grad()
    loss = model(input_ids=ids, position_ids=position_ids, labels=ids, use_cache=False).loss
    loss.backward()
    return loss.detach().float(), {n: p.grad.float() for n, p in model.named_parameters() if p.grad is not None}


def _compiled(device: int) -> int:
    return sum(len(kernel.device_caches[device][0]) for kernel in KERNELS)


def test_a_warmed_bf16_gemma4_stays_within_the_sdpa_noise_floor_and_compiles_nothing():
    """Against the fp32 SDPA model, the bf16 model's loss and every gradient within twice the bf16 SDPA model's error,
    on packed and unpacked rows of several lengths, the forward-only pass included, with no Triton compile after the
    warm-up."""
    patch_sdpa_for_wide_heads()
    name = register_flex_sliding_attention()
    torch.manual_seed(0)
    reference = _gemma4("sdpa").float()
    device = torch.cuda.current_device()
    for kernel in KERNELS:
        kernel.device_caches.clear()
    candidate = _gemma4(name).to(torch.bfloat16)
    candidate.load_state_dict(reference.state_dict())
    warm_flex_sliding_kernels(candidate, dtype=torch.bfloat16)
    warmed = _compiled(device)
    assert warmed == len(KERNELS), f"premise: the warm-up compiled {warmed} binaries"
    sdpa = _gemma4("sdpa").to(torch.bfloat16)
    sdpa.load_state_dict(reference.state_dict())
    calls = []
    for lengths in ([300, 150, 40], [513], [129, 1, 64]):
        generator = torch.Generator().manual_seed(sum(lengths))
        ids = torch.randint(3, TINY_GEMMA4_WIDE_HEAD_CONFIG["vocab_size"], (1, sum(lengths)), generator=generator)
        ids = ids.cuda()
        position_ids = torch.cat([torch.arange(n) for n in lengths]).unsqueeze(0).cuda()
        ref_loss, ref_grads = _loss_and_grads(reference, ids, position_ids)
        sdpa_loss, sdpa_grads = _loss_and_grads(sdpa, ids, position_ids)
        with patch.object(
            sdpa_flex_sliding, "wide_head_attention", _counting(wide_head_attention.wide_head_attention, calls)
        ):
            loss, grads = _loss_and_grads(candidate, ids, position_ids)
            with torch.no_grad():
                candidate(input_ids=ids, position_ids=position_ids, use_cache=False)
        assert abs(loss - ref_loss) <= 2 * abs(sdpa_loss - ref_loss) + 1e-3, f"{lengths}: loss"
        for key, want in ref_grads.items():
            floor = fro_rel_err(sdpa_grads[key], want)
            assert fro_rel_err(grads[key], want) <= 2 * floor + 1e-3, f"{lengths}: {key}"
    assert len(calls) == 3 * 2, f"premise: {len(calls)} wide-head calls, want the global layer's two per row"
    assert _compiled(device) == warmed, "a call compiled after the warm-up"


@gpu_test_main(exact_world_size=1, prefix="wide_head_attention")
@patch.dict("os.environ", {"HALO_WIDE_HEAD_FLASH": "1"})
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for rows, packed in ((ROWS, False), (PACKED_ROWS, True)):
        record_check(
            checks,
            f"real_shapes_match_fp64_no_worse_than_mem_efficient[{rows}]",
            lambda rows=rows, packed=packed: test_real_shapes_match_fp64_no_worse_than_mem_efficient(
                list(rows), packed
            ),
        )
    record_check(
        checks, "the_dispatch_takes_exactly_the_calls_it_serves", test_the_dispatch_takes_exactly_the_calls_it_serves
    )
    record_check(
        checks,
        "a_warmed_bf16_gemma4_stays_within_the_sdpa_noise_floor_and_compiles_nothing",
        test_a_warmed_bf16_gemma4_stays_within_the_sdpa_noise_floor_and_compiles_nothing,
    )
    return {"checks": checks}


if __name__ == "__main__":
    run()

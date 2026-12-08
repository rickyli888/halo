#!/usr/bin/env python
"""Inkling 2's attention residuals on the toolkit's forwards, the attention-residual kernel under the default knob
and the matmuls without it: the block residual at Inkling-2-Small's width (4608) over the eight finished blocks of the
final residual, 8,192 tokens, one and three queries, and Inkling-2-Mini's message read (width 2304, four queries, 16,384
tokens). Both match upstream's residual, which transformers 5.24 runs as the eager attention, and the kernel peaks
below it in its forward and backward."""

import os
import time
from types import SimpleNamespace

import torch
from transformers.models.inkling2.modeling_inkling2 import Inkling2BlockAttentionResidual
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopMessageAttentionResidual

from halo.models.families.inkling2 import (
    UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD,
    UPSTREAM_MESSAGE_ATTENTION_RESIDUAL_FORWARD,
    _block_attention_residual_forward,
    _message_attention_residual_forward,
)
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

DEV = "cuda"
HIDDEN, BLOCKS, TOKENS = 4608, 8, 8192
KNOB = "HALO_INKLING2_KERNELS"


def _scored(forward, module, block_states, partial, probe):
    """``(outputs, input and query gradients, seconds, peak GiB above the inputs)`` of one forward and backward."""
    block_states.grad = partial.grad = module.query.grad = None
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    start = time.perf_counter()
    outputs = torch.stack(tuple(forward(module, block_states, partial)))
    (outputs * probe).sum().backward()
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    peak = (torch.cuda.max_memory_allocated() - base) / 2**30
    return (
        outputs.detach(),
        (block_states.grad.float(), partial.grad.clone(), module.query.grad.clone()),
        seconds,
        peak,
    )


def _compare(name, upstream_forward, toolkit_forward, module, block_states, partial, probe) -> None:
    runs = {}
    for label, forward, knob in (
        ("upstream", upstream_forward, "1"),
        ("kernel", toolkit_forward, "1"),
        ("matmuls", toolkit_forward, "0"),
    ):
        os.environ[KNOB] = knob
        _scored(forward, module, block_states, partial, probe)
        runs[label] = _scored(forward, module, block_states, partial, probe)
    os.environ.pop(KNOB)
    upstream = runs["upstream"]
    log(f"  {name}: " + ", ".join(f"{k} {v[2] * 1e3:.1f} ms / {v[3]:.2f} GiB peak" for k, v in runs.items()))
    for label in ("kernel", "matmuls"):
        toolkit = runs[label]
        torch.testing.assert_close(toolkit[0], upstream[0], rtol=1e-4, atol=1e-4)
        # The block states' gradient is bf16: the two fp32 sums round to neighbouring values.
        torch.testing.assert_close(toolkit[1][0], upstream[1][0], rtol=1e-2, atol=2e-2)
        partial_tolerance = 1e-4 if partial.dtype == torch.float32 else 2e-2
        torch.testing.assert_close(toolkit[1][1], upstream[1][1], rtol=partial_tolerance, atol=partial_tolerance)
        # Summed over every position, in another order: held as a whole to fp32 sums' agreement.
        query_error = (toolkit[1][2] - upstream[1][2]).norm() / upstream[1][2].norm()
        assert query_error < 1e-4, f"{label}'s query gradient is {query_error:.2e} off upstream's"
    # The matmuls hold upstream's fp32 stack and its normalized copy; the kernel holds neither.
    kernel_peak = runs["kernel"][3]
    assert kernel_peak < upstream[3], f"the kernel peaks at {kernel_peak:.2f} GiB, upstream {upstream[3]:.2f}"


def _inputs(generator, tokens, blocks, hidden, queries, partial_dtype):
    # The decoder hands the finished blocks in the run dtype and the partial block in its own.
    block_states = torch.randn(1, tokens, blocks, hidden, device=DEV, dtype=torch.bfloat16, generator=generator)
    partial = torch.randn(1, tokens, hidden, device=DEV, generator=generator).to(partial_dtype)
    probe = torch.randn(queries, 1, tokens, hidden, device=DEV, generator=generator)
    return block_states.requires_grad_(), partial.requires_grad_(), probe


def check_block_residual(num_queries: int) -> None:
    config = SimpleNamespace(hidden_size=HIDDEN, _attn_implementation="eager")
    module = Inkling2BlockAttentionResidual(config, num_queries=num_queries).to(DEV)
    generator = torch.Generator(device=DEV).manual_seed(num_queries)
    torch.nn.init.normal_(module.query, std=1.0, generator=generator)
    inputs = _inputs(generator, TOKENS, BLOCKS, HIDDEN, num_queries, torch.float32)
    _compare(
        f"{num_queries} queries, {TOKENS:,} tokens fwd+bwd",
        UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD,
        _block_attention_residual_forward,
        module,
        *inputs,
    )


def check_message_read() -> None:
    """Inkling-2-Mini's: twelve looped layers' four queries, read at one layer over four finished blocks."""
    hidden, tokens, layer = 2304, 16384, 5
    config = SimpleNamespace(
        hidden_size=hidden, loop_layer_index_start=6, loop_layer_index_end=18, _attn_implementation="eager"
    )
    module = Inkling2LoopMessageAttentionResidual(config).to(DEV)
    generator = torch.Generator(device=DEV).manual_seed(4)
    torch.nn.init.normal_(module.query, std=1.0, generator=generator)
    block_states, partial, probe = _inputs(generator, tokens, 4, hidden, 4, torch.bfloat16)
    _compare(
        f"message read, {tokens:,} tokens fwd+bwd",
        lambda m, b, p: UPSTREAM_MESSAGE_ATTENTION_RESIDUAL_FORWARD(m, b, p, layer).unbind(-2),
        lambda m, b, p: _message_attention_residual_forward(m, b, p, layer).unbind(-2),
        module,
        block_states,
        partial,
        probe,
    )


@gpu_test_main(exact_world_size=1, prefix="inkling2_block_residual", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "one_query", lambda: check_block_residual(1))
    record_check(checks, "three_queries", lambda: check_block_residual(3))
    record_check(checks, "message_read", check_message_read)
    return {"checks": checks}


if __name__ == "__main__":
    run()

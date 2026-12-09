"""Inkling 2's patched forwards, on its classes and on Inkling-2-Mini's copies of them: the router and Mini's message
gates at the run dtype, the compact relative logits ``inkling2_relative_flex`` reads, short convolutions whose taps
stop at the start of each packed document, and under ``HALO_INKLING2_KERNELS`` the unweighted norm on torch's fused
kernel and the attention residuals, short convolutions, L2 clips, output gates and message gates on Triton kernels,
one launch per direction each, else as upstream's ops."""

from __future__ import annotations

import functools
import itertools
import logging
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.env import env_flag
from halo.kernels.attention_residual import MAX_STATES, attention_residual, warm_attention_residual_kernels
from halo.kernels.l2_clip import l2_clip, warm_l2_clip_kernels
from halo.kernels.message_gate import message_gate_input, message_gate_mix, warm_message_gate_kernels
from halo.kernels.short_convolution import short_convolution, warm_short_convolution_kernels
from halo.kernels.sigmoid_gate import sigmoid_gate, warm_sigmoid_gate_kernels
from halo.log import warn_once
from halo.models.attention.inkling2_relative_flex import (
    INKLING2_RELATIVE_FLEX,
    inkling2_backward_reserve,
    uses_inkling2_recompute_cache,
)
from halo.models.gradient_checkpointing import active_recompute_scope, fits_device_memory, patch_layer_forward
from halo.models.introspection.param_roles import FP32_INTERLAYER_RESIDUAL_ATTR
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.segment_markers import positions_restart
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# ``Inkling2TopKRouter``'s renormalization floor.
_TOPK_WEIGHT_NORM_EPS = 1e-20
# Kept for the parity tests: this module is the only one that replaces them.
UPSTREAM_GET_RELATIVE_DISTANCE = inkling2_modeling.get_relative_distance
UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD = inkling2_modeling.Inkling2BlockAttentionResidual.forward
UPSTREAM_LOOP_GET_RELATIVE_DISTANCE = inkling2_loop_modeling.get_relative_distance
UPSTREAM_MESSAGE_ATTENTION_RESIDUAL_FORWARD = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual.forward
UPSTREAM_UNWEIGHTED_RMS_NORM_FORWARD = inkling2_modeling.Inkling2UnweightedRMSNorm.forward

# Set on the forward's ``position_ids``: per kernel size, the convolution taps that cross a document start, and
# whether a row restarts.
_CROSSING_TAPS_ATTR = "_inkling2_crossing_taps"
_RESTARTS_ATTR = "_inkling2_restarts"

_RESIDUAL_CLASSES = (
    inkling2_modeling.Inkling2BlockAttentionResidual,
    inkling2_loop_modeling.Inkling2LoopBlockAttentionResidual,
    inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual,
)


def _family_classes(name: str) -> tuple[type[nn.Module], ...]:
    return getattr(inkling2_modeling, f"Inkling2{name}"), getattr(inkling2_loop_modeling, f"Inkling2Loop{name}")


_SHORT_CONVOLUTION_CLASSES = _family_classes("ShortConvolution")
_DYNAMIC_SHORT_CONVOLUTION_CLASSES = _family_classes("DynamicShortConvolution")
_SCALED_L2_CLIP_CLASSES = _family_classes("ScaledL2Clip") + _family_classes("LogScaledL2Clip")
_LOG_SCALED_L2_CLIP_CLASSES = _family_classes("LogScaledL2Clip")
_L2_CLIP_CLASSES = _family_classes("L2Clip")
_KEY_VALUE_PROJECTION_CLASSES = _family_classes("KeyValueProjection")
_GATED_OUTPUT_PROJECTION_CLASSES = _family_classes("GatedOutputProjection")

# The input dtypes whose norm upstream computes in fp32 and rounds once, as torch's fused kernel does.
_FUSED_NORM_DTYPES = (torch.bfloat16, torch.float16, torch.float32)

# Per decoder layer, by tokens per call: the bytes a training call keeps for its backward without its checkpoint.
_KEPT_BYTES_ATTR = "_inkling2_unchecked_bytes"
# Per decoder layer, by tokens per call and the call's place among the layer's calls in one forward: whether it runs
# without its checkpoint. Fixed once decided, so every later step, and a CUDA graph captured on one, runs the same calls.
_UNCHECKED_PLAN_ATTR = "_inkling2_unchecked_plan"
# On a forward's ``position_ids``, per decoder layer: the calls the layer has made in that forward.
_LAYER_CALLS_ATTR = "_inkling2_layer_calls"
# The multiple of the backward's reserve a call run without its checkpoint leaves free, above every recompute cache's.
_UNCHECKED_RESERVE_SHARE = 2.0

_warned_residual_fallbacks: set[int] = set()


def _router_forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The upstream router matmuls fp32 hidden states against a weight transformers pins to fp32; the toolkit trains
    that weight at the run dtype (FSDP2 takes one dtype per shard group), so it is upcast at use."""
    flat = hidden_states.float().reshape(-1, self.hidden_dim)
    logits = F.linear(flat, self.weight.float())
    scores = self.score_fn(logits)
    indices = torch.topk(scores + self.e_score_correction_bias, self.top_k, dim=-1, sorted=False).indices
    weights = scores.gather(1, indices)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + _TOPK_WEIGHT_NORM_EPS)
    return logits, weights * self.routed_scaling_factor, indices


def uses_inkling2_kernels() -> bool:
    """Read per call, so a test or an A/B toggles without reinstalling. Under autocast upstream's matmuls run in the
    autocast dtype, which neither fused path computes, so autocast takes upstream's forms."""
    return env_flag("HALO_INKLING2_KERNELS", True) and not torch.is_autocast_enabled("cuda")


def _runs_kernel(states: torch.Tensor, *parameters: nn.Parameter) -> bool:
    """Whether a CUDA input in a dtype the layer kernels take runs them: their backward reaches inputs only, so a
    trained parameter of the layer takes upstream's forward, as do the knob off and autocast."""
    return (
        states.is_cuda
        and states.dtype in _FUSED_NORM_DTYPES
        and uses_inkling2_kernels()
        and not any(parameter.requires_grad for parameter in parameters)
    )


def _attention_residual(self, block_states, partial_block_states, queries):
    """Each position's ``[queries, hidden]`` queries attend over its normalized block states, finished and partial, as
    ``[..., queries, hidden]`` fp32. Upstream routes this through the attention interface, which runs the eager
    attention for this family, the same two matmuls and softmax as the fallback here; on CUDA one Triton kernel per
    direction computes it without the fp32 ``[..., blocks, hidden]`` stack and its normalized copy."""
    states = block_states.shape[-2] + 1
    if partial_block_states.is_cuda and uses_inkling2_kernels():
        if states <= MAX_STATES:
            return attention_residual(block_states, partial_block_states, queries, self.norm.eps)
        if is_global_main_process():
            warn_once(
                logger,
                _warned_residual_fallbacks,
                states,
                "%s reads %d block states, past the attention-residual kernel's %d; it runs as matmuls.",
                type(self).__name__,
                states,
                MAX_STATES,
            )
    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    stacked_states = self.norm(stacked_states)
    hidden_size = stacked_states.shape[-1]
    # [..., blocks, queries], normalized over the blocks
    weights = (stacked_states @ queries.float().T * hidden_size**-0.5).softmax(dim=-2)
    return weights.transpose(-1, -2) @ stacked_states


def _block_attention_residual_forward(self, block_states, partial_block_states):
    """Under SDPA the memory-efficient kernel's backward holds a gradient tile of a whole query block per position,
    three times the matmuls' peak at Inkling-2-Small's width."""
    queries = self.query.view(-1, partial_block_states.shape[-1])
    return _attention_residual(self, block_states, partial_block_states, queries).unbind(-2)


def _gate_projection(linear: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
    """``linear`` through its own call, which FSDP2's unshard hooks and a PEFT adapter wrap, on input at its weight's
    dtype: fp32 where the run keeps the pin (fp32 masters), the run dtype where it casts it, which upstream's fp32
    input would not meet."""
    return linear(inputs.to(linear.weight.dtype)).float()


def _message_gate_forward(self, hidden_states: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
    """Inkling-2-Mini's ``(1 - forget) * hidden + gain * message``. Upstream runs the two gate projections on fp32
    inputs against the weights it pins to fp32, which the run dtype casts. Under the kernels the norms and the mix
    each take one launch around the three projections."""
    hidden_states, message = hidden_states.float(), message.float()
    if _runs_kernel(hidden_states):
        gate_inputs = message_gate_input(hidden_states, message, self.norm.eps, self.down_proj.weight.dtype)
        gate_hidden_states = self.down_proj(gate_inputs).float()
        forget = self.forget_gate_proj(gate_hidden_states.to(self.forget_gate_proj.weight.dtype))
        gain = self.message_gate_proj(gate_hidden_states.to(self.message_gate_proj.weight.dtype))
        return message_gate_mix(hidden_states, message, forget, gain)
    gate_hidden_states = torch.cat([self.norm(hidden_states), self.norm(message)], dim=-1)
    gate_hidden_states = self.down_proj(gate_hidden_states.to(self.down_proj.weight.dtype)).float()
    forget_gate = torch.tanh(_gate_projection(self.forget_gate_proj, gate_hidden_states))
    message_gate = torch.tanh(_gate_projection(self.message_gate_proj, gate_hidden_states))
    return (1 - forget_gate) * hidden_states + message_gate * message


def _message_attention_residual_forward(self, block_states, partial_block_states, loop_layer_idx):
    """Inkling-2-Mini's messages: a looped layer's four queries (query, key, value, MLP) attend over the previous
    pass's block states. Upstream hands them to the attention interface, which under ``inkling2_relative_flex`` would
    run the toolkit kernel on a call that has no heads."""
    return _attention_residual(self, block_states, partial_block_states, self.query[loop_layer_idx])


def _unweighted_rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    """Upstream's fp32 ``x * rsqrt(mean(x^2) + eps)`` cast back to the input dtype, as torch's fused kernel computes it
    in one launch per direction; another dtype, the knob off or autocast run upstream's forward, which Mini's class
    copies."""
    if hidden_states.dtype not in _FUSED_NORM_DTYPES or not uses_inkling2_kernels():
        return UPSTREAM_UNWEIGHTED_RMS_NORM_FORWARD(self, hidden_states)
    return F.rms_norm(hidden_states, (hidden_states.shape[-1],), None, self.eps)


def _l2_clip_forward(upstream):
    """``L2Clip`` on the clip kernel."""

    def forward(self, hidden_states):
        if not _runs_kernel(hidden_states):
            return upstream(self, hidden_states)
        return l2_clip(hidden_states, self.threshold)

    return forward


def _scaled_l2_clip_forward(upstream):
    """``ScaledL2Clip`` on the clip kernel, its scale frozen."""

    def forward(self, hidden_states, position_ids=None):
        if not _runs_kernel(hidden_states, self.scale):
            return upstream(self, hidden_states, position_ids)
        return l2_clip(hidden_states, self.threshold, self.scale)

    return forward


def _log_scaled_l2_clip_forward(upstream):
    """``LogScaledL2Clip`` on the clip kernel: the scaled clip rounded to the input dtype, then the log-scale of each
    token's position, in one launch."""

    def forward(self, hidden_states, position_ids):
        if not _runs_kernel(hidden_states, self.scale) or position_ids.dim() != 2:
            return upstream(self, hidden_states, position_ids)
        log_scale = self.log_scale
        return l2_clip(
            hidden_states,
            self.l2_clip.threshold,
            self.scale,
            position_ids,
            log_scale.log_scaling_alpha,
            float(log_scale.log_scaling_n_floor),
        )

    return forward


def _gated_output_projection_forward(upstream):
    """The attention output gated by the sigmoid of its layer input's projection, on the gate kernel, before the
    output projection."""

    def forward(self, attn_output, hidden_states):
        if not _runs_kernel(attn_output):
            return upstream(self, attn_output, hidden_states)
        return self.linear(sigmoid_gate(attn_output, self.gate_proj(hidden_states)))

    return forward


def _relative_distance_forward(upstream):
    """Without a cache, every layer's distance is ``arange(q)[:, None] - arange(q)[None, :]``, which the model builds
    as two dense int64 ``[q_len, q_len]`` matrices held through the decoder loop (16 GiB at 32,768 tokens) while
    ``inkling2_relative_flex`` reads only their shape. Here it is a zero-stride view of that shape, and the eager bias
    rebuilds the values for its own layer."""

    @functools.wraps(upstream)
    def get_relative_distance(inputs_embeds, cache, is_sliding):
        if cache is not None:
            return upstream(inputs_embeds, cache, is_sliding)
        q_len = inputs_embeds.shape[1]
        return torch.zeros((), dtype=torch.long, device=inputs_embeds.device).expand(q_len, q_len)

    return get_relative_distance


def _relative_position_bias_forward(upstream):
    """Under ``inkling2_relative_flex``, the ``[batch, heads, q_len, rel_extent]`` logits in place of the dense
    ``[batch, heads, q_len, kv_len]`` bias the eager path adds."""

    def forward(self, hidden_states, relative_distance, position_ids):
        # A KV-cache decode step has fewer queries than keys and runs the eager attention.
        q_len, kv_len = relative_distance.shape[-2:]
        if not getattr(self, "emits_compact_logits", False) or q_len != kv_len:
            if relative_distance.stride() == (0, 0):  # get_relative_distance's stand-in for an uncached forward
                positions = torch.arange(q_len, device=relative_distance.device)
                relative_distance = positions[:, None] - positions[None, :]
            return upstream(self, hidden_states, relative_distance, position_ids)
        relative_states = self.linear(hidden_states).view(*hidden_states.shape[:-1], self.num_heads, -1)
        relative_states = self.norm(relative_states, position_ids)
        # relative_states: [batch, q_len, num_heads, d_rel] -> [batch, num_heads, q_len, rel_extent]
        return (relative_states @ self.proj).transpose(1, 2)

    return forward


def _decoder_layer_forward(upstream):
    """Sets what the layer's patched modules read for this call: whether the relative logits stay compact, and on each
    short convolution the ``position_ids`` of a full-sequence forward (None under a KV cache). Set per layer call, so
    a gradient-checkpoint recompute, which calls the layer again, sets it too, as does each pass of a looped layer."""

    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        attention = self.self_attn
        attention.relative_position_bias.emits_compact_logits = (
            attention.config._attn_implementation == INKLING2_RELATIVE_FLEX
        )
        positions = kwargs.get("position_ids") if kwargs.get("cache") is None else None
        convolutions = (
            attention.k_proj.sconv,
            attention.v_proj.sconv,
            self.post_attention_convolution,
            self.post_mlp_convolution,
        )
        for convolution in convolutions:
            convolution.document_positions = positions
        try:
            hidden_states = args[0] if args else kwargs["hidden_states"]
            return _learning_kept_bytes(self, hidden_states, lambda: upstream(self, *args, **kwargs))
        finally:
            for convolution in convolutions:
                convolution.document_positions = None

    return forward


def _learning_kept_bytes(layer: nn.Module, hidden_states: torch.Tensor, call):
    """``call()``; in a training call on CUDA, learns per length the bytes ``layer`` keeps for its backward when it runs
    without its checkpoint: what such a call keeps, or a checkpointed call's first pass plus its recompute."""
    scope = active_recompute_scope()
    training = scope.grad_enabled if scope is not None else torch.is_grad_enabled()
    if not (training and layer.training and hidden_states.is_cuda and uses_inkling2_recompute_cache()):
        return call()
    before = torch.cuda.memory_allocated(hidden_states.device)
    out = call()
    kept = torch.cuda.memory_allocated(hidden_states.device) - before
    slot = scope.slot(layer, "kept bytes") if scope is not None else None
    if slot is not None and not scope.is_recompute:
        slot["first pass"] = kept
        return out
    if slot is not None:
        kept += slot["first pass"]
    learned = layer.__dict__.setdefault(_KEPT_BYTES_ATTR, {})
    tokens = hidden_states.shape[:-1].numel()
    # A looped layer's later passes also keep their messages' gradient paths, so the largest call sets the estimate.
    learned[tokens] = max(learned.get(tokens, 0), kept)
    return out


def _decoder_layer_call(self, *args, **kwargs):
    """A training call runs without its checkpoint where :func:`_runs_unchecked` plans it; otherwise it checkpoints.
    Its gradients match the checkpointed call's within rounding: a parameter several calls use sums them in another
    order."""
    if not (
        self.gradient_checkpointing
        and self.training
        and torch.is_grad_enabled()
        and _runs_unchecked(self, args, kwargs.get("position_ids"))
    ):
        return GradientCheckpointingLayer.__call__(self, *args, **kwargs)
    self.gradient_checkpointing = False
    try:
        return GradientCheckpointingLayer.__call__(self, *args, **kwargs)
    finally:
        self.gradient_checkpointing = True


def _runs_unchecked(layer: nn.Module, args: tuple, position_ids: torch.Tensor | None) -> bool:
    """Whether this call runs without its checkpoint: decided on the first call of its length and place in the forward
    once the layer has learned what such a call keeps (:func:`_fits_unchecked`), then the same on every later step."""
    if not args or not uses_inkling2_recompute_cache():
        return False
    hidden_states = args[0]
    tokens = hidden_states.shape[:-1].numel()
    key = (tokens, _layer_call_index(layer, position_ids))
    kept = layer.__dict__.get(_KEPT_BYTES_ATTR, {}).get(tokens)
    if kept is None:
        return False
    plan = layer.__dict__.setdefault(_UNCHECKED_PLAN_ATTR, {})
    if key not in plan:
        plan[key] = _fits_unchecked(hidden_states, kept)
    return plan[key]


def _layer_call_index(layer: nn.Module, position_ids: torch.Tensor | None) -> int:
    """The calls ``layer`` made before this one in the forward ``position_ids`` belongs to: a looped layer's pass."""
    if position_ids is None:
        return 0
    calls = getattr(position_ids, _LAYER_CALLS_ATTR, None)
    if calls is None:
        calls = {}
        setattr(position_ids, _LAYER_CALLS_ATTR, calls)
    index = calls.get(id(layer), 0)
    calls[id(layer)] = index + 1
    return index


def _fits_unchecked(hidden_states: torch.Tensor, kept: int) -> bool:
    """Whether ``kept`` bytes fit the device past twice the backward's reserve, below every recompute cache's."""
    tokens = hidden_states.shape[:-1].numel()
    reserve = _UNCHECKED_RESERVE_SHARE * inkling2_backward_reserve(tokens, hidden_states.shape[-1])
    return fits_device_memory(hidden_states.device, kept + int(reserve))


def crossing_taps(position_ids: torch.Tensor, kernel_size: int) -> tuple[tuple[int, torch.Tensor], ...]:
    """Per lag, the tokens of a one-row ``position_ids`` whose tap at that lag reaches into the previous document:
    ``position < lag <= token index``. Empty on a row holding one document."""
    if getattr(position_ids, _RESTARTS_ATTR, None) is False:
        return ()
    cache = getattr(position_ids, _CROSSING_TAPS_ATTR, None)
    if cache is None:
        cache = {}
        setattr(position_ids, _CROSSING_TAPS_ATTR, cache)
    if kernel_size not in cache:
        positions = position_ids[0]
        index = torch.arange(positions.shape[0], device=positions.device)
        taps = []
        for lag in range(1, kernel_size):
            tokens = torch.nonzero((positions < lag) & (index >= lag)).squeeze(-1)
            if tokens.numel():
                taps.append((lag, tokens))
        cache[kernel_size] = tuple(taps)
    return cache[kernel_size]


def _has_restart(position_ids: torch.Tensor) -> bool:
    restarts = getattr(position_ids, _RESTARTS_ATTR, None)
    if restarts is None:
        restarts = positions_restart(position_ids)
        setattr(position_ids, _RESTARTS_ATTR, restarts)
    return restarts


def _layer_crossing_taps(convolution, hidden_states: torch.Tensor) -> tuple[tuple[int, torch.Tensor], ...]:
    positions = getattr(convolution, "document_positions", None)
    if positions is None or positions.dim() != 2:
        return ()
    if positions.shape[0] != 1:
        if _has_restart(positions):
            raise ValueError(
                f"position_ids of shape {tuple(positions.shape)} restart inside a row: the short convolutions stop "
                "their taps at document starts on one [1, N] row only; packed documents run as one [1, N] row."
            )
        return ()
    taps = crossing_taps(positions, convolution.conv_kernel_size)
    if taps and hidden_states.shape[0] != 1:
        raise ValueError(
            f"A batch of {hidden_states.shape[0]} rows shares one position_ids row that restarts; packed documents "
            "run as one [1, N] row."
        )
    return taps


def _short_convolution_forward(upstream):
    """On a packed row, the upstream convolution less the taps that reach into the previous document; a row holding
    one document runs the upstream forward. Under the kernels, either in one launch, the taps stopped by position; a
    ``seq_idx``, which upstream reads, keeps upstream's forward."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input=None, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        if cache is None and kwargs.get("seq_idx") is None and _runs_kernel(hidden_states, self.conv1d.weight):
            positions = self.document_positions if taps else None
            divisor = math.sqrt(self.conv_kernel_size + 1)
            return short_convolution(hidden_states, self.conv1d.weight.squeeze(1), None, conv_mask, positions, divisor)
        if not taps:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        input_dtype = hidden_states.dtype
        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        weight = self.conv1d.weight.squeeze(1)
        out = inkling2_modeling.causal_conv1d_fn(context, weight, self.conv1d.bias)
        # Output t sums weight[:, K - 1 - lag] * x[t - lag]; remove the terms whose source token is another document's.
        for lag, tokens in taps:
            leaked = weight[:, self.conv_kernel_size - 1 - lag, None] * context[0][:, tokens - lag]
            out = out.index_add(-1, tokens, -leaked.to(out.dtype).unsqueeze(0))
        out = (out.transpose(1, 2) + residual) / math.sqrt(self.conv_kernel_size + 1)
        return out.to(input_dtype)

    return forward


def _dynamic_short_convolution_forward(upstream):
    """On a packed row, the upstream convolution with each tap's weight zeroed where it reaches into the previous
    document; a row holding one document runs the upstream forward. Under the kernels, either in one launch past the
    tap projection, the taps stopped by position."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        if cache is None and kwargs.get("seq_idx") is None and _runs_kernel(hidden_states, self.static_weight):
            batch_size, seq_len, _ = hidden_states.shape
            dynamic = self.weight_proj(dynamic_input).view(batch_size, seq_len, self.num_heads, self.conv_kernel_size)
            positions = self.document_positions if taps else None
            divisor = math.sqrt(2 * self.conv_kernel_size + 1)
            return short_convolution(hidden_states, self.static_weight, dynamic, conv_mask, positions, divisor)
        if not taps:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        kernel_size = self.conv_kernel_size
        input_dtype = hidden_states.dtype
        batch_size, seq_len, hidden_size = hidden_states.shape
        dynamic_weights = self.weight_proj(dynamic_input).float()
        dynamic_weights = dynamic_weights.view(batch_size, seq_len, self.num_heads, 1, kernel_size)
        weights = self.static_weight.float().T.view(self.num_heads, -1, kernel_size) + dynamic_weights
        # The tap at lag l reads the token l back, which is in this token's document only while l <= its position.
        positions = self.document_positions[0]
        reach = positions[:, None] >= torch.arange(kernel_size, device=positions.device)
        weights = weights * reach[None, :, None, None, :]

        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        context = F.pad(context, (kernel_size - 1, 0))
        windows = context.unfold(-1, kernel_size, 1).flip(-1).transpose(1, 2)
        windows = windows.reshape(batch_size, seq_len, self.num_heads, -1, kernel_size)
        out = (windows * weights).sum(-1).reshape(batch_size, seq_len, hidden_size)
        return ((out + residual) / math.sqrt(2 * kernel_size + 1)).to(input_dtype)

    return forward


def _text_model_forward(upstream):
    """Without ``position_ids`` and without a cache, the tokens numbered from 0 as upstream numbers them, on a tensor
    marked as restarting nowhere, so the short convolutions take no host read to look for document starts."""

    @functools.wraps(upstream)
    def forward(
        self, input_ids=None, attention_mask=None, position_ids=None, cache=None, inputs_embeds=None, **kwargs
    ):
        if position_ids is None and cache is None and kwargs.get("past_key_values") is None:
            tokens = input_ids if input_ids is not None else inputs_embeds
            position_ids = torch.arange(tokens.shape[1], device=tokens.device).unsqueeze(0)
            setattr(position_ids, _RESTARTS_ATTR, False)
        return upstream(
            self,
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )

    return forward


_CONVOLUTION_PARAMETERS = ("self", "hidden_states", "dynamic_input", "cache", "conv_mask", "cache_offset", "kwargs")


def _patch_module(modeling, prefix: str, decoder_layers: tuple[str, ...]) -> None:
    """One modeling module's copies of the Inkling 2 classes, ``prefix`` naming them (``Inkling2``, ``Inkling2Loop``)."""

    def cls(name: str):
        return getattr(modeling, f"{prefix}{name}")

    router = cls("TopKRouter")
    if router.forward is _router_forward:
        return
    upstream = {
        "relative_distance": modeling.get_relative_distance,
        "relative_position_bias": cls("RelativePositionBias").forward,
        "short_convolution": cls("ShortConvolution").forward,
        "dynamic_short_convolution": cls("DynamicShortConvolution").forward,
        "l2_clip": cls("L2Clip").forward,
        "scaled_l2_clip": cls("ScaledL2Clip").forward,
        "log_scaled_l2_clip": cls("LogScaledL2Clip").forward,
        "gated_output_projection": cls("GatedOutputProjection").forward,
    }
    text_model = cls("TextModel")
    verify_upstream_parameters(
        text_model.forward,
        ("self", "input_ids", "attention_mask", "position_ids", "cache", "inputs_embeds", "use_cache", "kwargs"),
        "_text_model_forward",
    )
    verify_upstream_parameters(router.forward, ("self", "hidden_states"), "_router_forward")
    verify_upstream_parameters(
        upstream["relative_distance"], ("inputs_embeds", "cache", "is_sliding"), "_relative_distance_forward"
    )
    verify_upstream_parameters(
        upstream["relative_position_bias"],
        ("self", "hidden_states", "relative_distance", "position_ids"),
        "_relative_position_bias_forward",
    )
    verify_upstream_parameters(upstream["short_convolution"], _CONVOLUTION_PARAMETERS, "_short_convolution_forward")
    verify_upstream_parameters(
        upstream["dynamic_short_convolution"], _CONVOLUTION_PARAMETERS, "_dynamic_short_convolution_forward"
    )
    verify_upstream_parameters(upstream["l2_clip"], ("self", "hidden_states"), "_l2_clip_forward")
    for name in ("scaled_l2_clip", "log_scaled_l2_clip"):
        verify_upstream_parameters(upstream[name], ("self", "hidden_states", "position_ids"), f"_{name}_forward")
    verify_upstream_parameters(
        upstream["gated_output_projection"],
        ("self", "attn_output", "hidden_states"),
        "_gated_output_projection_forward",
    )
    verify_upstream_parameters(
        cls("BlockAttentionResidual").forward,
        ("self", "block_states", "partial_block_states"),
        "_block_attention_residual_forward",
    )
    verify_upstream_parameters(
        cls("UnweightedRMSNorm").forward, ("self", "hidden_states"), "_unweighted_rms_norm_forward"
    )
    patch_layer_forward(text_model, _text_model_forward(text_model.forward))
    patch_layer_forward(router, _router_forward)
    modeling.get_relative_distance = _relative_distance_forward(upstream["relative_distance"])
    patch_layer_forward(cls("BlockAttentionResidual"), _block_attention_residual_forward)
    patch_layer_forward(cls("UnweightedRMSNorm"), _unweighted_rms_norm_forward)
    patch_layer_forward(
        cls("RelativePositionBias"), _relative_position_bias_forward(upstream["relative_position_bias"])
    )
    patch_layer_forward(cls("ShortConvolution"), _short_convolution_forward(upstream["short_convolution"]))
    patch_layer_forward(
        cls("DynamicShortConvolution"), _dynamic_short_convolution_forward(upstream["dynamic_short_convolution"])
    )
    patch_layer_forward(cls("L2Clip"), _l2_clip_forward(upstream["l2_clip"]))
    patch_layer_forward(cls("ScaledL2Clip"), _scaled_l2_clip_forward(upstream["scaled_l2_clip"]))
    patch_layer_forward(cls("LogScaledL2Clip"), _log_scaled_l2_clip_forward(upstream["log_scaled_l2_clip"]))
    patch_layer_forward(
        cls("GatedOutputProjection"), _gated_output_projection_forward(upstream["gated_output_projection"])
    )
    for name in decoder_layers:
        layer = cls(name)
        patch_layer_forward(layer, _decoder_layer_forward(layer.forward))
        layer.__call__ = _decoder_layer_call


def inkling2_residual_layouts(model: nn.Module) -> set[tuple[torch.device, int, int]]:
    """``(device, hidden size, queries per call)`` of each attention residual of ``model``."""
    return {
        (module.query.device, module.query.shape[-1], 1 if module.query.dim() == 1 else module.query.shape[-2])
        for module in model.modules()
        if isinstance(module, _RESIDUAL_CLASSES)
    }


def warm_inkling2_residual_kernels(model: nn.Module) -> None:
    """Compile the attention-residual kernels each CUDA residual of ``model`` launches, for block states in the input
    embedding's dtype (bf16 and fp32 on a model without one), so no step compiles one. Rank-local; a no-op with the
    knob off."""
    if not uses_inkling2_kernels() or not torch.cuda.is_available():
        return
    layouts = sorted((layout for layout in inkling2_residual_layouts(model) if layout[0].type == "cuda"), key=str)
    if not layouts:
        return
    embeddings = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
    block_dtypes = (embeddings.weight.dtype,) if embeddings is not None else (torch.bfloat16, torch.float32)
    for (device, hidden, queries), block_dtype in itertools.product(layouts, block_dtypes):
        warm_attention_residual_kernels(device, block_dtype, hidden, queries)
    logger.info(f"Compiled the attention-residual kernels of {len(layouts)} residual layout(s) (forward and backward)")


def _output_dtype(linear: nn.Module, dtype: torch.dtype) -> torch.dtype:
    """``linear``'s output dtype for ``dtype`` inputs: its weight's, or the input's over a quantized weight."""
    return linear.weight.dtype if linear.weight.is_floating_point() else dtype


def _layer_kernel_warmups(module: nn.Module, dtype: torch.dtype) -> dict[tuple, functools.partial]:
    """The layer-kernel warm-up ``module`` needs for ``dtype`` inputs, keyed by what its kernels compile on."""
    if isinstance(module, _SHORT_CONVOLUTION_CLASSES):
        taps = module.conv1d.weight.squeeze(1)
        key = ("static convolution", taps.device, dtype, taps.dtype, taps.shape[1])
        return {key: functools.partial(warm_short_convolution_kernels, dtype, taps, None, 1)}
    if isinstance(module, _DYNAMIC_SHORT_CONVOLUTION_CLASSES):
        taps, dynamic_dtype = module.static_weight, _output_dtype(module.weight_proj, dtype)
        key = ("dynamic convolution", taps.device, dtype, taps.dtype, dynamic_dtype, *taps.shape, module.num_heads)
        return {key: functools.partial(warm_short_convolution_kernels, dtype, taps, dynamic_dtype, module.num_heads)}
    if isinstance(module, _SCALED_L2_CLIP_CLASSES):
        log_scaled = isinstance(module, _LOG_SCALED_L2_CLIP_CLASSES)
        scale = module.scale.detach()
        key = ("l2 clip", scale.device, dtype, scale.dtype, scale.shape[-1], log_scaled)
        return {key: functools.partial(warm_l2_clip_kernels, scale.device, dtype, *scale.shape, scale, log_scaled)}
    if isinstance(module, _KEY_VALUE_PROJECTION_CLASSES) and isinstance(module.norm, _L2_CLIP_CLASSES):
        device = module.linear.weight.device
        key = ("l2 clip", device, dtype, None, module.head_dim, False)
        return {key: functools.partial(warm_l2_clip_kernels, device, dtype, 1, module.head_dim, None, False)}
    if isinstance(module, _GATED_OUTPUT_PROJECTION_CLASSES):
        device, logit_dtype = module.gate_proj.weight.device, _output_dtype(module.gate_proj, dtype)
        key = ("output gate", device, dtype, logit_dtype)
        return {key: functools.partial(warm_sigmoid_gate_kernels, device, dtype, logit_dtype)}
    if isinstance(module, inkling2_loop_modeling.Inkling2LoopMessageGate):
        device = module.down_proj.weight.device
        dtypes = (
            module.down_proj.weight.dtype,
            _output_dtype(module.forget_gate_proj, dtype),
            _output_dtype(module.message_gate_proj, dtype),
        )
        width = module.forget_gate_proj.out_features
        key = ("message gate", device, width, *dtypes)
        return {key: functools.partial(warm_message_gate_kernels, device, width, torch.float32, dtypes[0], dtypes[1:])}
    return {}


def warm_inkling2_layer_kernels(model: nn.Module) -> None:
    """Compile the short-convolution, L2-clip, output-gate and message-gate kernels each CUDA module of ``model``
    launches, for inputs in the input embedding's dtype, so no step compiles one. Rank-local; a no-op with the knob
    off."""
    if not uses_inkling2_kernels() or not torch.cuda.is_available():
        return
    embeddings = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
    dtype = embeddings.weight.dtype if embeddings is not None else torch.bfloat16
    warmups = {}
    for module in model.modules():
        warmups.update(_layer_kernel_warmups(module, dtype))
    warmups = {key: warm for key, warm in warmups.items() if key[1].type == "cuda"}
    for warm in warmups.values():
        warm()
    if warmups:
        logger.info(f"Compiled the layer kernels of {len(warmups)} Inkling 2 layout(s) (forward and backward)")


def apply_inkling2_patches() -> None:
    """Inkling 2's and Inkling-2-Mini's modules, each patched once, and the kernels' warm-ups registered."""
    register_kernel_warmup(warm_inkling2_residual_kernels)
    register_kernel_warmup(warm_inkling2_layer_kernels)
    _patch_module(inkling2_modeling, "Inkling2", ("SlidingDecoderLayer", "FullDecoderLayer"))
    message_residual = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual
    message_gate = inkling2_loop_modeling.Inkling2LoopMessageGate
    if message_residual.forward is not _message_attention_residual_forward:
        verify_upstream_parameters(
            message_residual.forward,
            ("self", "block_states", "partial_block_states", "loop_layer_idx"),
            "_message_attention_residual_forward",
        )
        verify_upstream_parameters(message_gate.forward, ("self", "hidden_states", "message"), "_message_gate_forward")
    _patch_module(
        inkling2_loop_modeling,
        "Inkling2Loop",
        ("SlidingDecoderLayer", "FullDecoderLayer", "SlidingLoopDecoderLayer", "FullLoopDecoderLayer"),
    )
    if message_residual.forward is not _message_attention_residual_forward:
        patch_layer_forward(message_residual, _message_attention_residual_forward)
        patch_layer_forward(message_gate, _message_gate_forward)
    # A later pass hands each looped layer its messages as an fp32 positional input, which one process keeps fp32. The
    # FSDP2 wrap's forward-input cast would round them to the run dtype at every looped layer, so it is left off.
    for name in ("SlidingLoopDecoderLayer", "FullLoopDecoderLayer"):
        setattr(getattr(inkling2_loop_modeling, f"Inkling2Loop{name}"), FP32_INTERLAYER_RESIDUAL_ATTR, True)

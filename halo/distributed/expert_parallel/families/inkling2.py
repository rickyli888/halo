"""EP layers for Inkling 2 (Thinking Machines): sigmoid-routed fused experts, softcapped SwiGLU, no shared expert;
and Inkling-2-Mini, whose MoE block is a copy of Inkling 2's."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.distributed.expert_parallel.moe_layer.frozen_banks import EPFrozenBankMixin
from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPGroupLimitedMoELayerBase
from halo.kernels.fused_glu import GluCombine
from halo.kernels.grouped_mm import grouped_mm
from halo.models.attention.inkling2_relative_flex import inkling2_backward_reserve, uses_inkling2_recompute_cache
from halo.models.gradient_checkpointing import replay_slot
from halo.models.moe.family_specs import INKLING2, INKLING2_LOOP


class EPInkling2MoELayer(EPFrozenBankMixin, EPGroupLimitedMoELayerBase):
    """``Inkling2TopKRouter`` selects top-k on ``sigmoid(logits)`` plus ``e_score_correction_bias``, renormalizes the
    unbiased scores and scales them by ``route_scale``: the group-limited template at one group. The expert activation
    takes gate and up together, so it is latched as the combine. Experts are bf16 parameters, or, under
    ``frozen_quantized_experts``, frozen banks in the release's NVFP4/MXFP8 layout."""

    HF_MODULE_NAMES = ("Inkling2SparseMoeBlock",)
    FAMILY = INKLING2
    _SHARED_EXPERT_REQUIRED = False
    # The router has no group limiting and always renormalizes; ``routed_scaling_factor`` stays required.
    _OPTIONAL_ROUTING_KNOBS = ("n_group", "num_group", "topk_group", "norm_topk_prob")

    # The multiple of the backward's reserve an expert GEMM's product leaves free when kept for the recompute: above the
    # attention's 1, which saves more per byte, and the first projection, twice the second's work, below the second.
    _REPLAY_RESERVE_SHARES = {"gate_up_proj": 1.25, "down_proj": 1.5}

    # The backward's reserve at the routed compute's length while its GEMMs may replay, else None.
    _replay_reserve: int | None = None

    def _router_logits(self, flat: torch.Tensor) -> torch.Tensor:
        """In fp32, as the upstream router; the weight is upcast too, since a loader may have cast it to the run
        dtype."""
        with torch.amp.autocast("cuda", enabled=False):
            return F.linear(self._router_input(flat).float(), self.gate.weight.float())

    def _adopt_expert_compute(self, original_layer: nn.Module, experts: nn.Module) -> None:
        """``Inkling2SoftcappedSwiGLU(gate, up)`` is the whole combine, latched as the fused combine at its two
        softcaps, which runs it eagerly off CUDA or under ``HALO_FUSED_GLU=0``."""
        self.act_fn = experts.act_fn
        self._fused_glu_mul = GluCombine.softcapped_swiglu(
            experts.act_fn.gate_softcap.softcap, experts.act_fn.up_softcap.softcap
        )

    def _compute_experts_grouped(
        self,
        tokens: torch.Tensor,
        experts: torch.Tensor,
        weights: torch.Tensor,
        output_dtype: torch.dtype,
        *,
        recv_counts: tuple[int, ...] | None,
    ) -> torch.Tensor:
        """The routed compute, whose expert GEMMs replay in a checkpoint's recompute; the kernel warm-up's, which the
        recompute does not rerun, take no replay slot."""
        if uses_inkling2_recompute_cache():
            self._replay_reserve = inkling2_backward_reserve(tokens.shape[0], self.hidden_dim)
        try:
            return super()._compute_experts_grouped(tokens, experts, weights, output_dtype, recv_counts=recv_counts)
        finally:
            self._replay_reserve = None

    def _expert_base_proj(
        self, x: torch.Tensor, weight_attr: str, offs: torch.Tensor, out_dtype: torch.dtype
    ) -> torch.Tensor:
        """A frozen bf16 weight's product kept from the first pass for the recompute, whose backward reads the same
        operands; a trained, quantized or banked weight computes it in both passes."""
        weight = getattr(self, weight_attr, None)
        replay = None
        if (
            self._replay_reserve is not None
            and isinstance(weight, nn.Parameter)
            and not weight.requires_grad
            and (self._lowp is None or not self._lowp.enabled)
        ):
            nbytes = x.shape[0] * weight.shape[-1] * x.element_size()
            share = self._REPLAY_RESERVE_SHARES.get(weight_attr, self._REPLAY_RESERVE_SHARES["down_proj"])
            replay = replay_slot(self, weight_attr, nbytes, x.device, int(share * self._replay_reserve))
        if replay is None:
            return super()._expert_base_proj(x, weight_attr, offs, out_dtype)
        return grouped_mm(x, weight.to(out_dtype), offs=offs, replay=replay)


class EPInkling2LoopMoELayer(EPInkling2MoELayer):
    """Inkling-2-Mini's ``Inkling2LoopSparseMoeBlock``, a copy of Inkling 2's block. A looped layer's block runs once
    per pass, each call its own dispatch and combine, and under gradient checkpointing its own frame, which the
    recompute replays."""

    HF_MODULE_NAMES = ("Inkling2LoopSparseMoeBlock",)
    FAMILY = INKLING2_LOOP

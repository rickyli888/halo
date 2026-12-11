"""CUDA graphs of the training backbone's forward and backward, one pair per input signature (``HALO_FORWARD_GRAPHS``):
:class:`ForwardGraphs` and its installer."""

from __future__ import annotations

import logging
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.utils._pytree import tree_flatten, tree_unflatten

from halo.env import env_flag
from halo.models.introspection.module_tree import CAPTURABLE_BACKBONE_ATTR, hidden_state_backbone
from halo.runtime.ranks import is_multi_rank_run

logger = logging.getLogger(__name__)

_MAX_CACHED = 2
# Set on a model once installed on: every step asks again, and finding the backbone walks the whole module tree.
_INSTALLED_ATTR = "_forward_graphs_installed"
# Token inputs carry data; every other integer or boolean tensor input is structure the capture specializes on.
_TOKEN_INPUTS = frozenset({"input_ids"})


@dataclass(slots=True)
class _GraphPair:
    """One signature's captured forward and backward and the static tensors they read and write."""

    forward: torch.cuda.CUDAGraph
    backward: torch.cuda.CUDAGraph
    static_inputs: dict[str, torch.Tensor]
    params: list[nn.Parameter]  # the trainable parameters the backward reaches
    outputs_spec: object
    static_outputs: list[object]
    differentiable: list[int]  # positions in ``static_outputs`` that carry a gradient
    static_grad_outputs: list[torch.Tensor]
    static_param_grads: list[torch.Tensor]  # the ``.grad`` buffers the backward graph accumulates into


class _Replay(torch.autograd.Function):
    """Replays the forward graph; its backward replays the backward graph and hands autograd the parameter grads."""

    @staticmethod
    def forward(ctx, pair: _GraphPair, *params: torch.Tensor) -> tuple[torch.Tensor, ...]:
        ctx.pair = pair
        pair.forward.replay()
        return tuple(pair.static_outputs[i].detach() for i in pair.differentiable)

    @staticmethod
    def backward(ctx, *grad_outputs: torch.Tensor | None) -> tuple[torch.Tensor | None, ...]:
        pair: _GraphPair = ctx.pair
        for static, grad in zip(pair.static_grad_outputs, grad_outputs, strict=True):
            if grad is None:
                static.zero_()
            else:
                static.copy_(grad)
        torch._foreach_zero_(pair.static_param_grads)
        pair.backward.replay()
        # Clones: the buffers are rewritten by the next replay, while ``.grad`` may hold this one across a window.
        return (None, *(grad.clone() for grad in pair.static_param_grads))


def _is_structure(name: str, tensor: torch.Tensor) -> bool:
    return name not in _TOKEN_INPUTS and not tensor.is_floating_point()


def _signature(kwargs: Mapping[str, object]) -> tuple | None:
    """A hashable key of the shapes and settings the capture specializes on, or None when a call cannot be captured."""
    key = []
    for name in sorted(kwargs):
        value = kwargs[name]
        if isinstance(value, torch.Tensor):
            if not value.is_cuda or value.requires_grad:
                return None
            key.append((name, tuple(value.shape), value.dtype, tuple(value.stride())))
        elif value is None or isinstance(value, (bool, int, float, str)):
            key.append((name, value))
        else:
            return None
    return tuple(key)


def _without_full_mask(kwargs: dict[str, object]) -> dict[str, object]:
    """``attention_mask`` dropped when it masks nothing, as transformers' mask builders drop it after a host read
    that no capture may hold."""
    mask = kwargs.get("attention_mask")
    if isinstance(mask, torch.Tensor) and bool(mask.all()):
        return {**kwargs, "attention_mask": None}
    return kwargs


class ForwardGraphs:
    """Runs a backbone's forward, and the backward from its hidden states into its trainable parameters, from a captured
    graph pair when the call can be captured, else eagerly. A pair specializes on its inputs' shapes and structural
    values (positions, masks), compared on the device before each replay. A batch no pair fits runs eagerly, and is
    captured when the next such batch repeats it; a signature whose capture fails runs eagerly from then on, and an
    out-of-memory during a capture drops every cached pair."""

    def __init__(self, backbone: nn.Module, forward: Callable[..., object]):
        self._backbone = backbone
        self._eager = forward
        self._pairs: OrderedDict[tuple, _GraphPair] = OrderedDict()
        self._failed: set[tuple] = set()
        self._last_uncaptured: tuple[tuple, dict[str, torch.Tensor]] | None = None

    def __call__(self, *args: object, **kwargs: object) -> object:
        if args or not self._applies():
            return self._eager(*args, **kwargs)
        kwargs = _without_full_mask(kwargs)
        key = _signature(kwargs)
        if key is None or key in self._failed:
            return self._eager(**kwargs)
        pair = self._pairs.get(key)
        if pair is not None and not self._same_structure(pair.static_inputs, kwargs):
            del self._pairs[key]
            pair = None
        if pair is None:
            if not self._repeats(key, kwargs):
                return self._eager(**kwargs)
            pair = self._capture(key, kwargs)
            if pair is None:
                return self._eager(**kwargs)
        self._pairs.move_to_end(key)
        return self._replay(pair, kwargs)

    def _applies(self) -> bool:
        return (
            env_flag("HALO_FORWARD_GRAPHS", True)
            and self._backbone.training
            and torch.is_grad_enabled()
            and not is_multi_rank_run()
            and torch.cuda.is_available()
            and not torch.cuda.is_current_stream_capturing()
        )

    def _repeats(self, key: tuple, kwargs: Mapping[str, object]) -> bool:
        """Whether the last call no pair fitted had this signature and structure. A capture costs several eager steps."""
        last, self._last_uncaptured = (
            self._last_uncaptured,
            (
                key,
                {
                    name: value.clone()
                    for name, value in kwargs.items()
                    if isinstance(value, torch.Tensor) and _is_structure(name, value)
                },
            ),
        )
        return last is not None and last[0] == key and self._same_structure(last[1], kwargs)

    @staticmethod
    def _same_structure(inputs: Mapping[str, torch.Tensor], kwargs: Mapping[str, object]) -> bool:
        """One host read: whether every structural input among ``inputs`` equals ``kwargs``' own."""
        same = [(value == kwargs[name]).all() for name, value in inputs.items() if _is_structure(name, value)]
        return not same or bool(torch.stack(same).all())

    def _replay(self, pair: _GraphPair, kwargs: Mapping[str, object]) -> object:
        for name, static in pair.static_inputs.items():
            if not _is_structure(name, static):
                static.copy_(kwargs[name])
        differentiable = _Replay.apply(pair, *pair.params)
        outputs = [o.clone() if isinstance(o, torch.Tensor) else o for o in pair.static_outputs]
        for position, tensor in zip(pair.differentiable, differentiable, strict=True):
            outputs[position] = tensor
        return tree_unflatten(outputs, pair.outputs_spec)

    def _capture(self, key: tuple, kwargs: Mapping[str, object]) -> _GraphPair | None:
        static_inputs = {name: value.clone() for name, value in kwargs.items() if isinstance(value, torch.Tensor)}
        static_kwargs = {**kwargs, **static_inputs}
        params = [param for param in self._backbone.parameters() if param.requires_grad]
        while len(self._pairs) >= _MAX_CACHED:
            self._pairs.popitem(last=False)
        try:
            pair = self._record(static_kwargs, static_inputs, params)
        except torch.OutOfMemoryError:
            self._pairs.clear()
            self._failed.add(key)
            torch.cuda.empty_cache()
            logger.warning("HALO_FORWARD_GRAPHS: out of memory while capturing; this shape runs eagerly.")
            return None
        except RuntimeError as error:  # a capture-unsafe op in the backbone: a host read, a sync, a CPU tensor
            self._failed.add(key)
            torch.cuda.synchronize()
            logger.warning(f"HALO_FORWARD_GRAPHS: capture failed, this shape runs eagerly: {error}", exc_info=True)
            return None
        self._pairs[key] = pair
        logger.info(
            f"HALO_FORWARD_GRAPHS: captured {type(self._backbone).__name__}'s forward and backward for "
            + ", ".join(f"{name} {tuple(t.shape)}" for name, t in sorted(static_inputs.items()))
        )
        return pair

    def _record(
        self, static_kwargs: dict[str, object], static_inputs: dict[str, torch.Tensor], params: list[nn.Parameter]
    ) -> _GraphPair:
        """Capture with ``.backward()`` into static ``.grad`` buffers: a reentrant checkpoint's inner backward
        accumulates parameter gradients there and never returns them through ``autograd.grad``. The live ``.grad`` of
        every parameter is restored after."""
        saved_grads = [param.grad for param in params]
        try:
            for param in params:
                param.grad = None
            self._warm(static_kwargs)
            used = [param for param in params if param.grad is not None]
            if not used:
                raise RuntimeError(f"{type(self._backbone).__name__}'s backward reaches no trainable parameter")
            static_param_grads = [torch.zeros_like(param) for param in used]
            for param in params:
                param.grad = None
            for param, grad in zip(used, static_param_grads, strict=True):
                param.grad = grad

            forward = torch.cuda.CUDAGraph()
            with torch.cuda.graph(forward):
                outputs = self._eager(**static_kwargs)
            static_outputs, outputs_spec = tree_flatten(outputs)
            positions = [i for i, t in enumerate(static_outputs) if isinstance(t, torch.Tensor) and t.requires_grad]
            static_grad_outputs = [torch.empty_like(static_outputs[i]) for i in positions]

            backward = torch.cuda.CUDAGraph()
            with torch.cuda.graph(backward, pool=forward.pool()):
                torch.autograd.backward([static_outputs[i] for i in positions], grad_tensors=static_grad_outputs)
            if any(param.grad is not grad for param, grad in zip(used, static_param_grads, strict=True)):
                raise RuntimeError("the backward replaced a parameter's gradient buffer instead of accumulating")
        finally:
            for param, grad in zip(params, saved_grads, strict=True):
                param.grad = grad
        return _GraphPair(
            forward=forward,
            backward=backward,
            static_inputs=static_inputs,
            params=used,
            outputs_spec=outputs_spec,
            static_outputs=[t.detach() if isinstance(t, torch.Tensor) else t for t in static_outputs],
            differentiable=positions,
            static_grad_outputs=static_grad_outputs,
            static_param_grads=static_param_grads,
        )

    def _warm(self, static_kwargs: dict[str, object]) -> None:
        """One eager forward and backward on a side stream: compiles, autotuning and lazy workspaces must not happen
        inside a capture."""
        current = torch.cuda.current_stream()
        side = torch.cuda.Stream()
        side.wait_stream(current)
        with torch.cuda.stream(side):
            outputs, _ = tree_flatten(self._eager(**static_kwargs))
            differentiable = [t for t in outputs if isinstance(t, torch.Tensor) and t.requires_grad]
            if not differentiable:
                raise RuntimeError(f"{type(self._backbone).__name__} returned no tensor carrying a gradient")
            torch.autograd.backward(differentiable, grad_tensors=[torch.ones_like(t) for t in differentiable])
        current.wait_stream(side)
        torch.cuda.synchronize()


def install_forward_graphs(model: nn.Module) -> None:
    """Route ``model``'s hidden-state backbone through :class:`ForwardGraphs` where its class declares
    :data:`CAPTURABLE_BACKBONE_ATTR`; idempotent, and a no-op on any other model."""
    if getattr(model, _INSTALLED_ATTR, False):
        return
    setattr(model, _INSTALLED_ATTR, True)
    backbone = hidden_state_backbone(model)
    if backbone is None or not getattr(type(backbone), CAPTURABLE_BACKBONE_ATTR, False):
        return
    if not isinstance(backbone.forward, ForwardGraphs):
        backbone.forward = ForwardGraphs(backbone, backbone.forward)

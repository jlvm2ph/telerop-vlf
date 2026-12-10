from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, cast

import torch
from torch import Tensor, nn

from .retina import KernelHeads, RetinalStage
from .screen import TeleROP


def group_importance(weights: Tensor, accumulated: Tensor, groups: int) -> Tensor:
    if weights.shape != accumulated.shape:
        raise ValueError("weight and accumulated gradient shapes differ")
    if groups <= 0 or weights.numel() % groups:
        raise ValueError("weight cannot be partitioned equally")
    mass = weights.detach().reshape(groups, -1).abs().sum(dim=1)
    sensitivity = accumulated.detach().reshape(groups, -1).norm(dim=1)
    result_tensor: Tensor = mass * sensitivity
    return result_tensor


def keep_above(scores: Tensor, threshold: float) -> list[int]:
    if scores.ndim != 1 or not scores.numel() or not torch.isfinite(scores).all():
        raise ValueError("need a finite vector of importance scores")
    if threshold < 0:
        raise ValueError("negative pruning threshold")
    selected = torch.nonzero(scores >= threshold).flatten().tolist()
    return selected or [int(scores.argmax())]


class GradientWindow:
    def __init__(self, network: TeleROP) -> None:
        self.sums: dict[str, Tensor] = {}
        self.observations = 0
        self.parameters = {}
        for i, module in enumerate(network.encoder.stages):
            stage = cast(RetinalStage, module)
            self.parameters[f"{i}.hidden"] = cast(nn.Linear, stage.mixer[1]).weight
            for name in ("query", "key", "value"):
                self.parameters[f"{i}.{name}"] = getattr(stage.kernel, name).weight

    def observe(self) -> None:
        for name, weight in self.parameters.items():
            if weight.grad is None:
                raise ValueError("pruning calibration requires backward gradients")
            if name not in self.sums:
                self.sums[name] = torch.zeros_like(weight)
            self.sums[name].add_(weight.grad.detach())
        self.observations += 1

    def rank(self, index: int, kernel: KernelHeads) -> tuple[Tensor, Tensor]:
        if not self.observations:
            raise ValueError("empty calibration window")
        weights = []
        gradients = []
        for key in ("query", "key", "value"):
            name = f"{index}.{key}"
            weights.append(self.parameters[name].detach().reshape(kernel.heads, -1))
            gradients.append(self.sums[name].reshape(kernel.heads, -1))
        heads = group_importance(torch.cat(weights, dim=1), torch.cat(gradients, dim=1), kernel.heads)
        hidden_key = f"{index}.hidden"
        hidden = self.parameters[hidden_key]
        return heads, group_importance(hidden, self.sums[hidden_key], hidden.shape[0])


@dataclass(frozen=True)
class StageSelection:
    heads: tuple[int, ...]
    hidden: tuple[int, ...]


def choose_structure(network: TeleROP, window: GradientWindow, threshold: float) -> list[StageSelection]:
    solution = []
    for i, module in enumerate(network.encoder.stages):
        stage = cast(RetinalStage, module)
        heads, channels = window.rank(i, stage.kernel)
        solution.append(
            StageSelection(tuple(keep_above(heads, threshold)), tuple(keep_above(channels, threshold)))
        )
    return solution


def checked_indices(ids: Sequence[int], size: int, device: torch.device) -> Tensor:
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("empty or duplicate pruning selection")
    if min(ids) < 0 or max(ids) >= size:
        raise ValueError("pruning selection exceeds the source layer")
    return torch.tensor(ids, device=device, dtype=torch.long)


def narrow_layer(layer: nn.Linear, ids: Tensor, output: bool) -> nn.Linear:
    dim = 0 if output else 1
    weight = layer.weight.detach().index_select(dim, ids)
    fresh = nn.Linear(
        weight.shape[1],
        weight.shape[0],
        bias=layer.bias is not None,
        device=weight.device,
        dtype=weight.dtype,
    )
    with torch.no_grad():
        fresh.weight.copy_(weight)
        if layer.bias is not None and fresh.bias is not None:
            fresh.bias.copy_(layer.bias.index_select(0, ids) if output else layer.bias)
    return fresh


def prune_stage(stage: RetinalStage, selected: StageSelection) -> None:
    kernel = stage.kernel
    device = kernel.query.weight.device
    heads = checked_indices(selected.heads, kernel.heads, device)
    hidden = checked_indices(selected.hidden, cast(nn.Linear, stage.mixer[1]).out_features, device)
    offsets = torch.arange(kernel.width, device=device)
    channels = (heads[:, None] * kernel.width + offsets).flatten()
    kernel.query = narrow_layer(kernel.query, channels, True)
    kernel.key = narrow_layer(kernel.key, channels, True)
    kernel.value = narrow_layer(kernel.value, channels, True)
    kernel.output = narrow_layer(kernel.output, channels, False)
    kernel.heads = len(selected.heads)
    stage.mixer[1] = narrow_layer(cast(nn.Linear, stage.mixer[1]), hidden, True)
    stage.mixer[3] = narrow_layer(cast(nn.Linear, stage.mixer[3]), hidden, False)


def apply_structure(network: TeleROP, plan: Sequence[StageSelection]) -> None:
    if len(plan) != len(network.encoder.stages):
        raise ValueError("pruning plan must cover every stage")
    for stage, selected in zip(network.encoder.stages, plan):
        prune_stage(cast(RetinalStage, stage), selected)

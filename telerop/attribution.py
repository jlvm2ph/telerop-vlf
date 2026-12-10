from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor
from torch.nn import functional as F

from .agreement import Perturbation, perturb
from .photometry import Batch
from .screen import TeleROP


def one_frame(batch: Batch) -> None:
    if batch.image.ndim != 4 or batch.image.shape[0] != 1:
        raise ValueError("spatial attribution expects one photograph")
    if not batch.image.is_floating_point():
        raise ValueError("image must be in floating point")


def normalize(tensor: Tensor) -> Tensor:
    low, high = tensor.amin(), tensor.amax()
    return (tensor - low) / (high - low).clamp_min(1e-12)


def integrated_image(model: TeleROP, batch: Batch, background: Tensor, steps: int) -> Tensor:
    one_frame(batch)
    if background.shape != batch.image.shape or steps < 1:
        raise ValueError("invalid integration path")
    model.eval()
    difference = (batch.image - background).detach()
    total = torch.zeros_like(difference)
    for step in range(steps + 1):
        image = (background + difference * (step / steps)).detach().requires_grad_(True)
        logit = model(replace(batch, image=image)).referral.sum()
        gradient = torch.autograd.grad(logit, image)[0]
        weight = 0.5 if step in (0, steps) else 1.0
        total += gradient * weight
    return normalize((difference * total / steps).abs().sum(dim=1)[0])


def grad_cam(model: TeleROP, batch: Batch) -> Tensor:
    one_frame(batch)
    model.eval()
    activations: list[Tensor] = []

    def capture(module: torch.nn.Module, args: tuple[Tensor, ...], output: Tensor) -> None:
        activations.append(output)

    handle = model.encoder.stages[-1].register_forward_hook(capture)
    try:
        prediction = model(batch).referral.sum()
    finally:
        handle.remove()
    value = activations[0]
    grad = torch.autograd.grad(prediction, value)[0].mean(dim=(-2, -1), keepdim=True)
    cam = (grad * value).sum(dim=1, keepdim=True).relu()
    enlarged = F.interpolate(cam, size=batch.image.shape[-2:], mode="bilinear", align_corners=False)
    return normalize(enlarged[0, 0].detach())


@dataclass(frozen=True)
class RegionRemoval:
    zone: int
    area: int
    relevance: float
    score_change: float


@torch.no_grad()
def ablate_zones(
    model: TeleROP, batch: Batch, relevance: Tensor, baseline: Tensor
) -> list[RegionRemoval]:
    one_frame(batch)
    if relevance.shape != batch.image.shape[-2:] or baseline.shape != batch.image.shape:
        raise ValueError("invalid masking input")
    model.eval()
    base_score = model(batch).referral.sigmoid().item()
    measures = []
    for zone in (1, 2, 3):
        mask = batch.zones[0] == zone
        if not mask.any():
            continue
        image = torch.where(mask[None, None], baseline, batch.image)
        shifted = model(replace(batch, image=image)).referral.sigmoid().item()
        measures.append(
            RegionRemoval(zone, int(mask.sum()), float(relevance[mask].mean()), base_score - shifted)
        )
    return measures


def image_curves(
    model: TeleROP, batch: Batch, relevance: Tensor, baseline: Tensor, intervals: int
) -> Perturbation:
    one_frame(batch)
    model.eval()
    source = batch.image.detach().cpu().numpy()[0].astype(np.float64)
    background = baseline.detach().cpu().numpy()[0].astype(np.float64)

    @torch.no_grad()
    def probability(values: NDArray[np.float64]) -> float:
        image = torch.as_tensor(values, device=batch.image.device, dtype=batch.image.dtype).unsqueeze(0)
        return float(model(replace(batch, image=image)).referral.sigmoid().item())

    return perturb(source, background, relevance.detach().cpu().numpy(), probability, intervals)

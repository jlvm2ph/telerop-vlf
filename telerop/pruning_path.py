from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence, cast

import torch

from .compression import GradientWindow, StageSelection, apply_structure, choose_structure
from .diagnostics import BinaryMetrics, binary_scores
from .photometry import RetinalFrames, collate
from .retina import RetinalStage
from .screen import TeleROP


@dataclass(frozen=True)
class PassResult:
    threshold: float
    parameters_before: int
    parameters_after: int
    accuracy: float
    auroc: float | None


def full_indices(model: TeleROP) -> list[StageSelection]:
    indices = []
    for module in model.encoder.stages:
        stage = cast(RetinalStage, module)
        hidden = cast(torch.nn.Linear, stage.mixer[1])
        indices.append(
            StageSelection(tuple(range(stage.kernel.heads)), tuple(range(hidden.out_features)))
        )
    return indices


def compose_selection(
    parent: Sequence[StageSelection], relative: Sequence[StageSelection]
) -> list[StageSelection]:
    if len(parent) != len(relative):
        raise ValueError("pruning stages differ between calibration passes")
    result = []
    for previous, narrowed in zip(parent, relative):
        if not narrowed.heads or not narrowed.hidden:
            raise ValueError("cannot remove an entire feature family")
        if min(narrowed.heads) < 0 or max(narrowed.heads) >= len(previous.heads):
            raise ValueError("head selection is outside the remaining structure")
        if min(narrowed.hidden) < 0 or max(narrowed.hidden) >= len(previous.hidden):
            raise ValueError("channel selection is outside the remaining structure")
        heads = tuple(previous.heads[i] for i in narrowed.heads)
        hidden = tuple(previous.hidden[i] for i in narrowed.hidden)
        if len(set(heads)) != len(heads) or len(set(hidden)) != len(hidden):
            raise ValueError("duplicate structural indices after composition")
        result.append(StageSelection(heads, hidden))
    return result


def calibration_window(model: TeleROP, frames: RetinalFrames, device: torch.device) -> GradientWindow:
    if frames.augment or any(row.split != "validation" for row in frames.rows):
        raise ValueError("pruning calibration must use deterministic validation frames")
    if not len(frames):
        raise ValueError("empty pruning calibration subset")
    model.eval()
    window = GradientWindow(model)
    for frame in frames:
        batch = collate([frame]).to(device)
        model.zero_grad(set_to_none=True)
        readout = model(batch)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(readout.referral, batch.referral)
        torch.autograd.backward(loss)
        window.observe()
    return window


@torch.no_grad()
def validate_structure(model: TeleROP, frames: RetinalFrames, device: torch.device) -> BinaryMetrics:
    scores = []
    targets = []
    model.eval()
    for frame in frames:
        batch = collate([frame]).to(device)
        score = model(batch).referral.sigmoid().item()
        scores.append(score)
        targets.append(frame.referral)
    return binary_scores(targets, scores)


def narrow_iteratively(
    model: TeleROP, frames: RetinalFrames, thresholds: Sequence[float], device: torch.device
) -> tuple[list[StageSelection], list[PassResult]]:
    if not thresholds or any(not math.isfinite(t) or t < 0 for t in thresholds):
        raise ValueError("pruning needs nonnegative finite thresholds")
    structure = full_indices(model)
    trajectory = []
    for threshold in thresholds:
        before = sum(p.numel() for p in model.parameters())
        window = calibration_window(model, frames, device)
        relative = choose_structure(model, window, threshold)
        revised = compose_selection(structure, relative)
        apply_structure(model, relative)
        structure = revised
        after = sum(p.numel() for p in model.parameters())
        evaluation = validate_structure(model, frames, device)
        trajectory.append(PassResult(threshold, before, after, evaluation.accuracy, evaluation.auroc))
    return structure, trajectory

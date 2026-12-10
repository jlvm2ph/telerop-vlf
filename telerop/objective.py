from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
from torch import Tensor
from torch.nn import functional as F

from .lexicon import PAD
from .photometry import Batch
from .screen import Reading
from .settings import Learning


@dataclass(frozen=True)
class TeacherSignal:
    logits: Tensor
    visual: Tensor
    attention: Tensor


class RetinaTeacher:
    def __init__(self, path: Path, device: torch.device) -> None:
        loader: Callable[..., torch.jit.ScriptModule] = torch.jit.load
        self.network = loader(str(path), map_location=device)
        self.network.eval()
        for parameter in self.network.parameters():
            parameter.requires_grad_(False)

    def __call__(self, batch: Batch) -> TeacherSignal:
        with torch.no_grad():
            outputs = self.network(batch.image, batch.prompt, batch.report[:, :-1])
        if not isinstance(outputs, dict) or set(outputs) != {"logits", "visual", "attention"}:
            raise ValueError("teacher adapter must return logits, visual and attention tensors")
        return TeacherSignal(outputs["logits"], outputs["visual"], outputs["attention"])


@dataclass(frozen=True)
class LossTerms:
    diagnostic: Tensor
    text: Tensor
    vessel: Tensor
    distilled: Tensor
    total: Tensor


def segmentation_loss(logits: Tensor, target: Tensor, annotated: Tensor, dice_weight: float) -> Tensor:
    if logits.shape != target.shape:
        raise ValueError("vessel target and output shapes differ")
    probability = logits.sigmoid().flatten(1)
    truth = target.flatten(1)
    inter = (probability * truth).sum(dim=1)
    total = probability.sum(dim=1) + truth.sum(dim=1)
    dice = 1 - (2 * inter / total.clamp_min(torch.finfo(logits.dtype).tiny))
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none").flatten(1).mean(1)
    return (bce + dice_weight * dice) * annotated


def word_loss(logits: Tensor, report: Tensor, available: Tensor) -> Tensor:
    target = report[:, 1:]
    pointwise = F.cross_entropy(logits.transpose(1, 2), target, ignore_index=PAD, reduction="none")
    count = target.ne(PAD).sum(1).clamp_min(1)
    return available * pointwise.sum(1) / count


def distillation_terms(
    reading: Reading, teacher: TeacherSignal, prompt: Tensor, settings: Learning
) -> Tensor:
    student = torch.stack([torch.zeros_like(reading.referral), reading.referral], dim=-1)
    if student.shape != teacher.logits.shape:
        raise ValueError("teacher adapter must return two aligned referral logits per image")
    if (
        teacher.visual.shape != reading.visual.shape
        or teacher.attention.shape != reading.attention.shape
    ):
        raise ValueError("teacher spatial tokens and fusion maps must be aligned by the adapter")
    temperature = settings.temperature
    kl = F.kl_div(
        (student / temperature).log_softmax(dim=-1),
        (teacher.logits.detach() / temperature).softmax(dim=-1),
        reduction="none",
    ).sum(dim=-1)
    visual = (reading.visual - teacher.visual.detach()).square().flatten(1).sum(1)
    delta = (reading.attention - teacher.attention.detach()) * prompt.ne(PAD)[:, None, None, :]
    attention = delta.square().flatten(1).sum(1)
    return settings.soft_targets * kl + settings.features * visual + settings.maps * attention


def objective(
    reading: Reading, batch: Batch, settings: Learning, teacher: TeacherSignal | None
) -> LossTerms:
    diagnostic = F.binary_cross_entropy_with_logits(reading.referral, batch.referral, reduction="none")
    for logits, label in (
        (reading.stage, batch.stage),
        (reading.zone, batch.zone),
        (reading.plus, batch.plus),
    ):
        diagnostic = diagnostic + F.cross_entropy(logits, label, reduction="none")
    text = word_loss(reading.words, batch.report, batch.has_report)
    vessel = torch.zeros_like(text)
    if reading.vessel is not None:
        vessel = segmentation_loss(reading.vessel, batch.mask, batch.has_mask, settings.dice)
    distilled = torch.zeros_like(text)
    if settings.distillation:
        if teacher is None:
            raise ValueError("nonzero distillation weight requires an aligned retinal teacher")
        distilled = distillation_terms(reading, teacher, batch.prompt, settings)
    total = diagnostic + text + vessel + settings.distillation * distilled
    return LossTerms(diagnostic, text, vessel, distilled, total)

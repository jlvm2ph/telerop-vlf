from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Sequence

import torch

from .agreement import Overlap
from .diagnostics import Assessment, by_subject, grade_table, regional_performance
from .photometry import RetinalFrames, collate
from .screen import TeleROP


@dataclass(frozen=True)
class GradedFrame:
    observation: Assessment
    stage: tuple[int, int]
    plus: tuple[int, int]
    zone: tuple[int, int]
    mask: Overlap | None


@torch.no_grad()
def read_grades(
    model: TeleROP, frames: RetinalFrames, batch_size: int, device: torch.device
) -> list[GradedFrame]:
    if batch_size < 1 or frames.augment:
        raise ValueError("evaluation requires deterministic preprocessing and a positive batch")
    model.eval()
    rows = []
    for start in range(0, len(frames), batch_size):
        indexes = range(start, min(len(frames), start + batch_size))
        batch = collate([frames[i] for i in indexes]).to(device)
        outcome = model(batch)
        scores = outcome.referral.sigmoid().tolist()
        stages = outcome.stage.argmax(dim=1).tolist()
        plus = outcome.plus.argmax(dim=1).tolist()
        zones = outcome.zone.argmax(dim=1).tolist()
        for j, index in enumerate(indexes):
            photo = frames.rows[index]
            overlap = None
            if outcome.vessel is not None and photo.mask:
                truth = batch.mask[j, 0].bool().cpu().numpy()
                guess = (outcome.vessel[j, 0] >= 0).cpu().numpy()
                overlap = Overlap.count(truth, guess)
            observation = Assessment(photo.site, photo.subject, photo.referral, scores[j])
            rows.append(
                GradedFrame(
                    observation,
                    (photo.stage, stages[j]),
                    (photo.plus, plus[j]),
                    (photo.zone - 1, zones[j]),
                    overlap,
                )
            )
    return rows


def assessment_table(readings: Sequence[GradedFrame], threshold: float) -> dict[str, Any]:
    if not readings:
        raise ValueError("empty evaluation cohort")
    observations = [row.observation for row in readings]
    report: dict[str, Any] = {}
    for name, units in (("photographs", observations), ("subjects", by_subject(observations))):
        result = regional_performance(units, threshold)
        report[name] = {site: asdict(metrics) for site, metrics in result.items()}
    for task, classes in (("stage", 6), ("plus", 3), ("zone", 3)):
        labels, predicted = zip(*(getattr(row, task) for row in readings))
        table, macro = grade_table(labels, predicted, classes)
        report[task] = {"grades": [asdict(x) for x in table], "macro_f1": macro}
    annotated = [row.mask for row in readings if row.mask is not None]
    total = Overlap(0, 0, 0)
    for item in annotated:
        total = total.combine(item)
    report["segmentation"] = {
        "annotated": len(annotated),
        "micro_dice": total.dice,
        "micro_iou": total.iou,
    }
    return report

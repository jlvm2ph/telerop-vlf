from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
from numpy.typing import NDArray

from .diagnostics import Curve, quotient, trapezoids

Mask = NDArray[np.bool_]
Map = NDArray[np.float64]


@dataclass(frozen=True)
class Overlap:
    intersection: int
    truth_area: int
    model_area: int

    @classmethod
    def count(cls, truth: Mask, model: Mask) -> Overlap:
        if truth.shape != model.shape or truth.ndim != 2:
            raise ValueError("expected aligned masks")
        a, b = truth.astype(bool), model.astype(bool)
        return cls(int((a & b).sum()), int(a.sum()), int(b.sum()))

    @property
    def dice(self) -> float | None:
        return quotient(2 * self.intersection, self.truth_area + self.model_area)

    @property
    def iou(self) -> float | None:
        return quotient(self.intersection, self.truth_area + self.model_area - self.intersection)

    @property
    def coverage(self) -> float | None:
        return quotient(self.intersection, self.truth_area)

    def combine(self, other: Overlap) -> Overlap:
        return Overlap(
            self.intersection + other.intersection,
            self.truth_area + other.truth_area,
            self.model_area + other.model_area,
        )


def consensus(votes: Sequence[int | None]) -> int | None:
    available = [v for v in votes if v is not None]
    if not available:
        return None
    winner, count = Counter(available).most_common(1)[0]
    return winner if count > len(votes) / 2 else None


@dataclass(frozen=True)
class ExpertFeature:
    score: float
    coverage: float
    votes: tuple[int | None, ...]

    def label(self, minimum_coverage: float) -> int | None:
        if not math.isfinite(self.score) or not 0 <= self.coverage <= 1:
            raise ValueError("invalid feature annotation")
        decision = consensus(self.votes)
        if decision is None:
            return None
        if decision not in (0, 1):
            raise ValueError("diagnostic relevance must be binary")
        return int(decision == 1 and self.coverage >= minimum_coverage)


def select_attribution_threshold(
    rows: Sequence[ExpertFeature], partition: str, coverage: float = 0.8
) -> float:
    if partition != "validation":
        raise ValueError("attribution tuning requires validation cases")
    scores = []
    targets = []
    for row in rows:
        target = row.label(coverage)
        if target is not None:
            targets.append(target)
            scores.append(row.score)
    return Curve.from_scores(targets, scores).youden()


@dataclass(frozen=True)
class Alignment:
    eligible: int
    excluded: int
    matched: int

    @property
    def rate(self) -> float | None:
        return quotient(self.matched, self.eligible)


def clinical_alignment(
    cases: Sequence[Sequence[ExpertFeature]], threshold: float, coverage: float = 0.8
) -> Alignment:
    eligible = 0
    matched = 0
    for case in cases:
        decisions = [feature.label(coverage) for feature in case]
        if not decisions or any(label is None for label in decisions):
            continue
        eligible += 1
        matched += int(all((f.score >= threshold) == bool(y) for f, y in zip(case, decisions)))
    return Alignment(eligible, len(cases) - eligible, matched)


def faithfulness(scores: Sequence[float], changes: Sequence[float]) -> float | None:
    a = np.asarray(scores, dtype=float)
    b = np.asarray(changes, dtype=float)
    if a.ndim != 1 or a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("invalid paired masking scores")
    if a.size < 2:
        return None
    a = a - a.mean()
    b = b - b.mean()
    return quotient(float(a @ b), float(np.linalg.norm(a) * np.linalg.norm(b)))


@dataclass(frozen=True)
class Perturbation:
    fraction: Map
    insertion: Map
    deletion: Map

    @property
    def insertion_auc(self) -> float:
        return trapezoids(self.fraction, self.insertion)

    @property
    def deletion_auc(self) -> float:
        return trapezoids(self.fraction, self.deletion)


def perturb(
    image: Map, baseline: Map, attribution: Map, assess: Callable[[Map], float], intervals: int
) -> Perturbation:
    if image.ndim != 3 or image.shape != baseline.shape or image.shape[1:] != attribution.shape:
        raise ValueError("expected CHW images and a spatial attribution map")
    if intervals < 1 or not np.isfinite(attribution).all():
        raise ValueError("invalid perturbation schedule")
    count = attribution.size
    order = np.argsort(-attribution.ravel(), kind="stable")
    steps = np.unique(np.linspace(0, count, min(intervals, count) + 1, dtype=int))
    values = image.reshape(image.shape[0], -1)
    background = baseline.reshape(image.shape[0], -1)
    inserted = background.copy()
    deleted = values.copy()
    start = 0
    ascending, descending = [], []
    for end in steps:
        pixels = order[start:end]
        inserted[:, pixels] = values[:, pixels]
        deleted[:, pixels] = background[:, pixels]
        ascending.append(assess(inserted.reshape(image.shape)))
        descending.append(assess(deleted.reshape(image.shape)))
        start = end
    return Perturbation(steps.astype(float) / count, np.asarray(ascending), np.asarray(descending))


@dataclass(frozen=True)
class ReaderRatings:
    counts: tuple[int, ...]
    mean: float | None
    alpha: float | None


def likert(ratings: Sequence[Sequence[int | None]]) -> ReaderRatings:
    coincidence = np.zeros((5, 5), dtype=float)
    totals = np.zeros(5, dtype=np.int64)
    for case in ratings:
        entries = [x for x in case if x is not None]
        if any(x < 1 or x > 5 for x in entries):
            raise ValueError("Likert grade must lie in 1 to 5")
        counts = np.bincount(entries, minlength=6)[1:]
        totals += counts
        if len(entries) > 1:
            coincidence += (np.outer(counts, counts) - np.diag(counts)) / (len(entries) - 1)
    margins = coincidence.sum(axis=0)
    count = float(margins.sum())
    alpha = None
    if count > 1:
        expected = (np.outer(margins, margins) - np.diag(margins)) / (count - 1)
        midrank = np.cumsum(margins) - margins / 2
        distances = (midrank[:, None] - midrank[None, :]) ** 2
        observed = float((coincidence * distances).sum())
        chance = float((expected * distances).sum())
        if chance:
            alpha = 1 - observed / chance
    mean = quotient(float(np.arange(1, 6) @ totals), float(totals.sum()))
    return ReaderRatings(tuple(totals.tolist()), mean, alpha)

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
from numpy.typing import NDArray

Vector = NDArray[np.float64]


def paired_binary(labels: Sequence[int], scores: Sequence[float]) -> tuple[NDArray[np.int64], Vector]:
    y = np.asarray(labels)
    s = np.asarray(scores, dtype=float)
    if y.ndim != 1 or not y.size or s.shape != y.shape:
        raise ValueError("scores and binary targets must be aligned vectors")
    if not np.isin(y, (0, 1)).all() or not np.isfinite(s).all():
        raise ValueError("invalid targets or scores")
    return y.astype(np.int64), s


def quotient(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator else None


def trapezoids(x: Vector, y: Vector) -> float:
    return float((np.diff(x) * (y[1:] + y[:-1]) * 0.5).sum())


@dataclass(frozen=True)
class Curve:
    thresholds: Vector
    tp: Vector
    fp: Vector
    positives: int
    negatives: int

    @classmethod
    def from_scores(cls, labels: Sequence[int], scores: Sequence[float]) -> Curve:
        y, s = paired_binary(labels, scores)
        order = np.argsort(-s, kind="stable")
        ranked = y[order]
        values = s[order]
        boundaries = np.r_[np.flatnonzero(np.diff(values)), y.size - 1]
        true = np.cumsum(ranked)[boundaries]
        false = 1 + boundaries - true
        return cls(
            np.r_[np.inf, values[boundaries]],
            np.r_[0.0, true],
            np.r_[0.0, false],
            int(y.sum()),
            int(y.size - y.sum()),
        )

    @property
    def auroc(self) -> float | None:
        if not self.positives or not self.negatives:
            return None
        return trapezoids(self.fp / self.negatives, self.tp / self.positives)

    @property
    def auprc(self) -> float | None:
        if not self.positives:
            return None
        size = self.tp + self.fp
        precision = np.divide(self.tp, size, out=np.ones_like(size), where=size > 0)
        return trapezoids(self.tp / self.positives, precision)

    def youden(self) -> float:
        if not self.positives or not self.negatives:
            raise ValueError("both target classes are needed for threshold selection")
        index = np.argmax((self.tp / self.positives - self.fp / self.negatives)[1:]) + 1
        return float(self.thresholds[index])


@dataclass(frozen=True)
class BinaryMetrics:
    n: int
    tp: int
    tn: int
    fp: int
    fn: int
    accuracy: float
    sensitivity: float | None
    specificity: float | None
    precision: float | None
    f1: float | None
    auroc: float | None
    auprc: float | None


def binary_scores(
    labels: Sequence[int], scores: Sequence[float], threshold: float = 0.5
) -> BinaryMetrics:
    y, s = paired_binary(labels, scores)
    if not math.isfinite(threshold):
        raise ValueError("decision threshold must be finite")
    predicted = s >= threshold
    tp = int(np.sum(predicted & (y == 1)))
    fp = int(np.sum(predicted & (y == 0)))
    tn = int(np.sum(~predicted & (y == 0)))
    fn = int(y.size - tp - tn - fp)
    curve = Curve.from_scores(labels, scores)
    return BinaryMetrics(
        int(y.size),
        tp,
        tn,
        fp,
        fn,
        (tp + tn) / y.size,
        quotient(tp, tp + fn),
        quotient(tn, tn + fp),
        quotient(tp, tp + fp),
        quotient(2 * tp, 2 * tp + fn + fp),
        curve.auroc,
        curve.auprc,
    )


@dataclass(frozen=True)
class Grade:
    level: int
    support: int
    precision: float | None
    recall: float | None
    f1: float | None


def grade_table(
    truth: Sequence[int], predictions: Sequence[int], classes: int
) -> tuple[list[Grade], float | None]:
    if not truth or len(truth) != len(predictions) or classes < 2:
        raise ValueError("invalid multiclass evaluation set")
    counts = np.zeros((classes, classes), dtype=np.int64)
    for target, pred in zip(truth, predictions):
        if not 0 <= target < classes or not 0 <= pred < classes:
            raise ValueError("grade outside the task range")
        counts[target, pred] += 1
    rows = []
    for i in range(classes):
        tp = int(counts[i, i])
        support = int(counts[i].sum())
        predicted = int(counts[:, i].sum())
        rows.append(
            Grade(
                i,
                support,
                quotient(tp, predicted),
                quotient(tp, support),
                quotient(2 * tp, predicted + support),
            )
        )
    defined = [row.f1 for row in rows if row.f1 is not None]
    return rows, float(np.mean(defined)) if defined else None


@dataclass(frozen=True)
class Assessment:
    site: str
    subject: str
    target: int
    score: float


def by_subject(records: Iterable[Assessment]) -> list[Assessment]:
    groups: dict[str, Assessment] = {}
    for row in records:
        previous = groups.get(row.subject)
        if previous is None:
            groups[row.subject] = row
        else:
            if previous.site != row.site:
                raise ValueError("subject appears in multiple centers")
            groups[row.subject] = Assessment(
                row.site, row.subject, max(previous.target, row.target), max(previous.score, row.score)
            )
    return list(groups.values())


def regional_performance(records: Sequence[Assessment], threshold: float) -> dict[str, BinaryMetrics]:
    groups: dict[str, list[Assessment]] = defaultdict(list)
    for row in records:
        groups[row.site].append(row)
    groups["pooled"] = list(records)
    return {
        site: binary_scores([r.target for r in rows], [r.score for r in rows], threshold)
        for site, rows in groups.items()
    }


def observed_convergence(
    rounds: Sequence[int], accuracy: Sequence[float], targets: Sequence[float]
) -> dict[str, object]:
    if not rounds or len(accuracy) != len(rounds):
        raise ValueError("unaligned training history")
    if any(a >= b for a, b in zip(rounds, rounds[1:])):
        raise ValueError("rounds must be strictly increasing")
    if not all(0 <= x <= 1 for x in (*accuracy, *targets)):
        raise ValueError("expected proportions")
    first = {
        str(t): next((r for r, score in zip(rounds, accuracy) if score >= t), None) for t in targets
    }
    slope = quotient(accuracy[-1] - accuracy[0], rounds[-1] - rounds[0])
    return {"first_crossing": first, "final": accuracy[-1], "gain_per_round": slope}

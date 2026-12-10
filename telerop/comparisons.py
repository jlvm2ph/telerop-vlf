from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .cohort import Photograph
from .diagnostics import Assessment, BinaryMetrics, binary_scores, by_subject, regional_performance


@dataclass(frozen=True)
class ModelScore:
    method: str
    photo: str
    probability: float


def read_scores(path: Path) -> list[ModelScore]:
    rows = []
    seen = set()
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if set(reader.fieldnames or ()) != {"method", "photo", "probability"}:
            raise ValueError("prediction table must identify the method, photograph and probability")
        for row in reader:
            key = (row["method"], row["photo"])
            probability = float(row["probability"])
            if not all(key) or key in seen:
                raise ValueError("missing or repeated method-photograph pair")
            if not 0 <= probability <= 1:
                raise ValueError("referral probability lies outside the unit interval")
            seen.add(key)
            rows.append(ModelScore(*key, probability))
    if not rows:
        raise ValueError("no predicted probabilities")
    return rows


def align_methods(
    rows: Sequence[Photograph], scores: Sequence[ModelScore], split: str
) -> dict[str, list[Assessment]]:
    if split not in {"validation", "test", "external"}:
        raise ValueError("comparison requires a held-out split")
    target = {r.photo: r for r in rows if r.split == split}
    if not target:
        raise ValueError("no photographs in the requested split")
    observations: dict[str, dict[str, Assessment]] = defaultdict(dict)
    for item in scores:
        if item.photo not in target:
            raise ValueError("prediction contains a photograph outside the requested partition")
        if item.photo in observations[item.method]:
            raise ValueError("duplicate prediction for a method")
        row = target[item.photo]
        observations[item.method][item.photo] = Assessment(
            row.site, row.subject, row.referral, item.probability
        )
    aligned = {}
    for method, result in observations.items():
        if result.keys() != target.keys():
            raise ValueError("comparison methods must cover the same photographs")
        aligned[method] = [result[key] for key in sorted(target)]
    return aligned


@dataclass(frozen=True)
class PairedDecisions:
    both_correct: int
    first_only: int
    second_only: int
    both_wrong: int

    @property
    def exact_p(self) -> float:
        from scipy.stats import binomtest

        discordant = self.first_only + self.second_only
        if not discordant:
            return 1.0
        return float(binomtest(self.first_only, discordant, 0.5).pvalue)


def paired_decisions(
    a: Sequence[Assessment], b: Sequence[Assessment], threshold: float
) -> PairedDecisions:
    if not a or len(a) != len(b):
        raise ValueError("both methods must contain all observations")
    counts = [0, 0, 0, 0]
    for first, second in zip(a, b):
        if (first.site, first.subject, first.target) != (second.site, second.subject, second.target):
            raise ValueError("paired evaluation rows are out of order")
        left = int((first.score >= threshold) != bool(first.target))
        right = int((second.score >= threshold) != bool(second.target))
        counts[2 * left + right] += 1
    return PairedDecisions(*counts)


@dataclass(frozen=True)
class Interval:
    count: int
    discarded: int
    lower: float | None
    upper: float | None


def cluster_difference(
    a: Sequence[Assessment], b: Sequence[Assessment], replicates: int, seed: int
) -> dict[str, Interval]:
    if replicates <= 0:
        raise ValueError("bootstrap requires positive replication count")
    paired_decisions(a, b, 0.5)
    clusters: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for i, row in enumerate(a):
        clusters[row.site][row.subject].append(i)
    stratified = [list(subjects.values()) for _, subjects in sorted(clusters.items())]
    rng = np.random.default_rng(seed)
    samples: dict[str, list[float]] = {"auroc": [], "auprc": [], "accuracy": []}
    for _ in range(replicates):
        indices = []
        for group in stratified:
            choices = rng.integers(len(group), size=len(group))
            for chosen in choices:
                indices.extend(group[int(chosen)])
        y = [a[i].target for i in indices]
        first = binary_scores(y, [a[i].score for i in indices])
        second = binary_scores(y, [b[i].score for i in indices])
        for metric, collection in samples.items():
            x, z = getattr(first, metric), getattr(second, metric)
            if x is not None and z is not None:
                collection.append(x - z)
    result = {}
    for metric, values in samples.items():
        quantiles = np.quantile(values, [0.025, 0.975]) if values else None
        result[metric] = Interval(
            len(values),
            replicates - len(values),
            float(quantiles[0]) if quantiles is not None else None,
            float(quantiles[1]) if quantiles is not None else None,
        )
    return result


def summarize_sites(metrics: Mapping[str, BinaryMetrics]) -> dict[str, dict[str, float | int | None]]:
    results = {}
    for name in ("accuracy", "sensitivity", "specificity", "precision", "f1", "auroc", "auprc"):
        values = [
            float(value)
            for site, row in metrics.items()
            if site != "pooled" and (value := getattr(row, name)) is not None
        ]
        results[name] = {
            "sites": len(values),
            "mean": float(np.mean(values)) if values else None,
            "sample_sd": float(np.std(values, ddof=1)) if len(values) > 1 else None,
        }
    return results


def benchmarking(
    rows: Sequence[Photograph],
    scores: Sequence[ModelScore],
    split: str,
    reference: str,
    replicates: int,
    seed: int,
) -> dict[str, Any]:
    groups = align_methods(rows, scores, split)
    if reference not in groups:
        raise ValueError("reference method missing from predictions")
    results = {}
    for name, values in groups.items():
        unique = by_subject(values)
        metrics = regional_performance(unique, 0.5)
        report: dict[str, Any] = {
            "patients": {k: asdict(v) for k, v in metrics.items()},
            "site_dispersion": summarize_sites(metrics),
            "photographs": asdict(regional_performance(values, 0.5)["pooled"]),
        }
        if name != reference:
            baseline = by_subject(groups[reference])
            decisions = paired_decisions(unique, baseline, 0.5)
            report["paired_decisions"] = asdict(decisions)
            report["exact_mcnemar_p"] = decisions.exact_p
            if replicates:
                differences = cluster_difference(values, groups[reference], replicates, seed)
                report["difference_intervals"] = {key: asdict(v) for key, v in differences.items()}
        results[name] = report
    return results

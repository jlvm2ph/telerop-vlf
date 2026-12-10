from __future__ import annotations

import math
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any, Sequence

from .accountant import Composition, Event, NoisePlan, SitePlan, calibrate
from .cohort import INTERNAL, Photograph
from .settings import Protocol


@dataclass(frozen=True)
class PatientBound:
    photographs: int
    epsilon: float
    delta: float | None
    informative: bool


def group_bound(photographs: int, epsilon: float, delta: float) -> PatientBound:
    if photographs <= 0 or not 0 <= epsilon < math.inf or not 0 < delta < 1:
        raise ValueError("invalid group privacy inputs")
    scaled = photographs * epsilon
    if photographs == 1:
        return PatientBound(1, epsilon, delta, True)
    if epsilon == 0:
        enlarged = delta * photographs
        return PatientBound(photographs, 0.0, min(1.0, enlarged), enlarged < 1)
    if scaled > 700:
        log_sum = scaled + math.log1p(-math.exp(-scaled)) - epsilon - math.log1p(-math.exp(-epsilon))
    else:
        log_sum = math.log(math.expm1(scaled)) - math.log(math.expm1(epsilon))
    enlarged_log = math.log(delta) + log_sum
    if enlarged_log >= 0:
        return PatientBound(photographs, scaled, 1.0, False)
    return PatientBound(photographs, scaled, math.exp(enlarged_log), True)


def make_plan(training: int, validation: int, spec: Protocol) -> SitePlan:
    if training < 1 or validation < 1:
        raise ValueError("local privacy planning needs both data partitions")
    rate = min(1.0, spec.learning.batch_size / training)
    iterations = spec.learning.local_epochs * math.ceil(1.0 / rate)
    return SitePlan(
        rate, iterations, spec.learning.rounds, validation, spec.privacy.adaptive, spec.privacy.weighted
    )


def contribution(events: Sequence[Event], delta: float) -> list[dict[str, Any]]:
    total = Composition(events)
    overall = total.bound(delta)
    result = []
    for purpose in sorted({e.purpose for e in events}):
        selected = [e for e in events if e.purpose == purpose]
        partial = Composition(selected, orders=(overall.order,))
        result.append(
            {
                "purpose": purpose,
                "releases": sum(e.count for e in selected),
                "order": overall.order,
                "rdp_at_joint_order": float(partial.values[0]),
            }
        )
    return result


def compare_schedules(rows: Sequence[Photograph], spec: Protocol) -> dict[str, Any]:
    reports = {}
    epsilon = spec.privacy.epsilon
    delta = spec.privacy.delta
    fixed = NoisePlan(spec.privacy.noise, spec.privacy.summary_noise, spec.privacy.quality_noise)
    for site in sorted({r.site for r in rows if r.site in INTERNAL}):
        train = [r for r in rows if r.site == site and r.split == "train"]
        valid = [r for r in rows if r.site == site and r.split == "validation"]
        plan = make_plan(len(train), len(valid), spec)
        fixed_events = fixed.events(plan, plan.rounds)
        fixed_result = Composition(fixed_events).bound(delta)
        prepared = calibrate(
            plan,
            epsilon,
            delta,
            spec.privacy.quality_epsilon,
            fixed.gradient,
            fixed.summary,
            fixed.quality,
            True,
        )
        calibrated = prepared.events(plan, plan.rounds)
        accounted = Composition(calibrated).bound(delta)
        counts = Counter(r.subject for r in train)
        multiplicity = max(counts.values())
        reports[site] = {
            "draw_probability": plan.rate,
            "updates_per_round": plan.steps,
            "fixed": asdict(fixed_result),
            "fixed_within_global_budget": fixed_result.epsilon <= epsilon,
            "calibrated": asdict(accounted),
            "noise": asdict(prepared),
            "release_costs": contribution(calibrated, delta),
            "largest_training_group_bound": asdict(group_bound(multiplicity, accounted.epsilon, delta)),
        }
    if not reports:
        raise ValueError("no participating internal centers")
    return {
        "scope": "prospective accounting under public fixed sizes and photograph add/remove adjacency",
        "sites": reports,
    }

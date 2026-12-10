from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence


@dataclass(frozen=True)
class Restrictions:
    parameters: int | None
    seconds: float | None
    activation_mb: float | None
    minimum_alignment: float | None
    epsilon: float | None
    delta: float | None

    def __post_init__(self) -> None:
        for value in (self.parameters, self.seconds, self.activation_mb, self.epsilon):
            if value is not None and (value <= 0 or not math.isfinite(value)):
                raise ValueError("invalid design ceiling")
        if self.minimum_alignment is not None and not 0 <= self.minimum_alignment <= 1:
            raise ValueError("invalid clinical alignment requirement")
        if self.delta is not None and not 0 < self.delta < 1:
            raise ValueError("invalid privacy failure probability")


@dataclass(frozen=True)
class DesignEvidence:
    candidate: str
    parameters: int
    validation_accuracy: float
    seconds: float | None
    activation_mb: float | None
    alignment: float | None
    epsilon: float | None
    delta: float | None
    platform: str | None

    def __post_init__(self) -> None:
        if not self.candidate or self.parameters < 1:
            raise ValueError("candidate needs a measured parameter count")
        if not 0 <= self.validation_accuracy <= 1:
            raise ValueError("invalid validation accuracy")
        if self.alignment is not None and not 0 <= self.alignment <= 1:
            raise ValueError("invalid measured clinical alignment")
        if self.seconds is not None and self.platform is None:
            raise ValueError("runtime evidence needs a measurement platform")
        for value in (self.seconds, self.activation_mb):
            if value is not None and (not math.isfinite(value) or value <= 0):
                raise ValueError("invalid measured device cost")
        if self.epsilon is not None and not (math.isfinite(self.epsilon) and self.epsilon >= 0):
            raise ValueError("invalid measured privacy bound")
        if self.delta is not None and not 0 < self.delta < 1:
            raise ValueError("invalid accounting delta")


@dataclass(frozen=True)
class Condition:
    metric: str
    measured: float | None
    limit: float
    status: str


def condition(metric: str, value: float | None, limit: float, upper: bool) -> Condition:
    if value is None:
        return Condition(metric, None, limit, "BLOCKED")
    satisfied = value <= limit if upper else value >= limit
    return Condition(metric, value, limit, "PASS" if satisfied else "FAIL")


def feasibility(evidence: DesignEvidence, limits: Restrictions, platform: str) -> list[Condition]:
    measured_on_target = evidence.platform == platform
    available_seconds = evidence.seconds if measured_on_target else None
    available_memory = evidence.activation_mb if measured_on_target else None
    results = []
    for metric, value, ceiling in (
        ("parameters", evidence.parameters, limits.parameters),
        ("seconds", available_seconds, limits.seconds),
        ("activation_mb", available_memory, limits.activation_mb),
        ("epsilon", evidence.epsilon, limits.epsilon),
        ("delta", evidence.delta, limits.delta),
    ):
        if ceiling is not None:
            results.append(condition(metric, value, ceiling, True))
    if limits.minimum_alignment is not None:
        results.append(condition("alignment", evidence.alignment, limits.minimum_alignment, False))
    return results


@dataclass(frozen=True)
class Selection:
    candidate: str | None
    criteria: dict[str, list[Condition]]
    status: str


def select_candidate(
    observations: Sequence[DesignEvidence],
    reference: str,
    platform: str,
    limits: Restrictions,
    tolerance: float = 0.04,
) -> Selection:
    if not 0 < tolerance < 1:
        raise ValueError("accuracy tolerance must lie between zero and one")
    by_name = {row.candidate: row for row in observations}
    if len(by_name) != len(observations) or reference not in by_name:
        raise ValueError("require unique candidates and a measured unpruned reference")
    floor = by_name[reference].validation_accuracy - tolerance
    criteria = {}
    eligible = []
    unresolved = []
    for observation in observations:
        checks = feasibility(observation, limits, platform)
        above = observation.validation_accuracy > floor
        checks.append(
            Condition(
                "accuracy_above_floor",
                observation.validation_accuracy,
                floor,
                "PASS" if above else "FAIL",
            )
        )
        criteria[observation.candidate] = checks
        states = {c.status for c in checks}
        if "FAIL" in states:
            continue
        if "BLOCKED" in states:
            unresolved.append(observation)
        else:
            eligible.append(observation)
    if not eligible:
        return Selection(None, criteria, "BLOCKED" if unresolved else "FAIL")
    choice = min(eligible, key=lambda item: (item.parameters, -item.validation_accuracy, item.candidate))
    if any(item.parameters <= choice.parameters for item in unresolved):
        return Selection(None, criteria, "BLOCKED")
    return Selection(choice.candidate, criteria, "PASS")


def design_report(path: Path) -> dict[str, Any]:
    document = json.loads(path.read_text())
    limits = Restrictions(**document["restrictions"])
    candidates = [DesignEvidence(**item) for item in document["validation"]]
    selection = select_candidate(candidates, document["reference"], document["platform"], limits)
    return asdict(selection)

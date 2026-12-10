from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np


@dataclass(frozen=True)
class TimedReading:
    method: str
    platform: str
    precision: str
    batch_size: int
    iteration: int
    seconds: float
    activation_bytes: int
    parameters: int
    floating_operations: int
    includes_geometry: bool

    def validate(self) -> None:
        if not self.method or not self.platform or not self.precision:
            raise ValueError("measurement needs method, precision and platform")
        if self.batch_size != 1 or self.iteration < 0:
            raise ValueError("per-image measurements require batch size one")
        if self.seconds <= 0 or not math.isfinite(self.seconds):
            raise ValueError("invalid observed runtime")
        if min(self.activation_bytes, self.parameters, self.floating_operations) < 1:
            raise ValueError("memory and model measurements must be positive")


@dataclass(frozen=True)
class TimingSummary:
    method: str
    platform: str
    precision: str
    count: int
    mean_seconds: float
    deviation_seconds: float | None
    peak_activation_mb: float
    weight_bytes: int | None
    parameters: int
    gflops: float
    includes_geometry: bool


def timing_table(entries: Sequence[TimedReading]) -> list[TimingSummary]:
    grouped: dict[tuple[str, str, str, bool], list[TimedReading]] = defaultdict(list)
    for row in entries:
        row.validate()
        grouped[row.method, row.platform, row.precision, row.includes_geometry].append(row)
    output = []
    for key, rows in sorted(grouped.items()):
        iterations = {row.iteration for row in rows}
        if len(iterations) != len(rows):
            raise ValueError("duplicate timing measurement")
        spec = {(row.parameters, row.floating_operations) for row in rows}
        if len(spec) != 1:
            raise ValueError("architecture cost varies within a measurement series")
        parameters, operations = next(iter(spec))
        values = [row.seconds for row in rows]
        element_size = {"fp32": 4, "fp16": 2, "bf16": 2, "int8": 1}.get(key[2])
        weight_bytes = parameters * element_size if element_size is not None else None
        output.append(
            TimingSummary(
                key[0],
                key[1],
                key[2],
                len(rows),
                float(np.mean(values)),
                float(np.std(values, ddof=1)) if len(values) > 1 else None,
                max(row.activation_bytes for row in rows) / 1e6,
                weight_bytes,
                parameters,
                operations / 1e9,
                key[3],
            )
        )
    return output


@dataclass(frozen=True)
class AuditObservation:
    method: str
    trial: str
    audit: str
    success: bool


def privacy_audits(rows: Sequence[AuditObservation]) -> dict[str, Any]:
    attempts: dict[tuple[str, str], list[bool]] = defaultdict(list)
    seen: set[tuple[str, str, str]] = set()
    for row in rows:
        if row.audit not in {"membership", "inversion"}:
            raise ValueError("unknown empirical privacy outcome")
        key = (row.method, row.trial, row.audit)
        if key in seen or not row.trial or not row.method or type(row.success) is not bool:
            raise ValueError("invalid or duplicate audit observation")
        seen.add(key)
        attempts[row.method, row.audit].append(row.success)
    result: dict[str, Any] = {}
    for (name, kind), successes in attempts.items():
        result.setdefault(name, {})[kind] = {
            "trials": len(successes),
            "successes": sum(successes),
            "success_rate": sum(successes) / len(successes),
        }
    return result


def summarize_measurements(path: Path) -> dict[str, Any]:
    values = json.loads(path.read_text())
    timings = [TimedReading(**row) for row in values.get("timing", [])]
    audits = [AuditObservation(**row) for row in values.get("privacy_audit", [])]
    if not timings and not audits:
        raise ValueError("measurement file contains no observations")
    return {
        "timing": [asdict(row) for row in timing_table(timings)],
        "privacy_audit": privacy_audits(audits),
    }

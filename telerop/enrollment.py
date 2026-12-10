from __future__ import annotations

import csv
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

from .cohort import Photograph


@dataclass(frozen=True)
class Intake:
    photo: str
    weeks: float
    grams: float
    blur: bool
    obscured: bool
    incomplete: bool

    def exclusions(self) -> tuple[str, ...]:
        result = []
        if not 24 <= self.weeks <= 32:
            result.append("gestational_age")
        if not 500 <= self.grams <= 1500:
            result.append("birth_weight")
        if self.blur:
            result.append("excessive_motion_blur")
        if self.obscured:
            result.append("obstructing_media")
        if self.incomplete:
            result.append("incomplete_field")
        return tuple(result)


def binary_flag(text: str) -> bool:
    if text not in {"0", "1"}:
        raise ValueError("image quality flags must be zero or one")
    return text == "1"


def read_intake(path: Path) -> dict[str, Intake]:
    result = {}
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        expected = {"photo", "weeks", "grams", "blur", "obscured", "incomplete"}
        if set(reader.fieldnames or ()) != expected:
            raise ValueError("screening intake has unexpected columns")
        for row in reader:
            photo = row["photo"]
            if not photo or photo in result:
                raise ValueError("missing or repeated intake code")
            result[photo] = Intake(
                photo,
                float(row["weeks"]),
                float(row["grams"]),
                binary_flag(row["blur"]),
                binary_flag(row["obscured"]),
                binary_flag(row["incomplete"]),
            )
    return result


@dataclass(frozen=True)
class Recruitment:
    reviewed: int
    included: int
    excluded: int
    subjects: int
    reasons: dict[str, int]
    overlap_exclusions: int


def eligible(
    rows: Sequence[Photograph], intake: Mapping[str, Intake]
) -> tuple[list[Photograph], Recruitment]:
    if {r.photo for r in rows} != intake.keys():
        raise ValueError("intake records must align with the cohort roster")
    kept = []
    reasons: Counter[str] = Counter()
    overlap = 0
    subject_facts: dict[str, tuple[float, float]] = {}
    for row in rows:
        record = intake[row.photo]
        traits = (record.weeks, record.grams)
        if subject_facts.setdefault(row.subject, traits) != traits:
            raise ValueError("birth characteristics differ within an infant")
        excluded = record.exclusions()
        if excluded:
            reasons.update(excluded)
            overlap += int(len(excluded) > 1)
        else:
            kept.append(row)
    return kept, Recruitment(
        len(rows),
        len(kept),
        len(rows) - len(kept),
        len({r.subject for r in kept}),
        dict(reasons),
        overlap,
    )

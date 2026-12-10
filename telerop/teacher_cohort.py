from __future__ import annotations

import csv
import hashlib
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset

from .cohort import relative_file
from .storage import digest_file

SOURCES = ("EyePACS", "Messidor-2")
PUBLIC_FIELDS = ("source", "local_id", "image", "subject", "eye", "partition", "dr_grade")


@dataclass(frozen=True)
class PublicFrame:
    source: str
    local_id: str
    image: str
    subject: str
    eye: str
    partition: str
    dr_grade: int | None = None


def parse_frame(row: Mapping[str, str]) -> PublicFrame:
    if row["source"] not in SOURCES:
        raise ValueError("unrecognized teacher corpus")
    if row["eye"] not in {"left", "right", "unknown"}:
        raise ValueError("invalid laterality")
    if row["partition"] not in {"adapt", "validation", "exclude", "unassigned"}:
        raise ValueError("invalid teacher partition")
    if any(not row[k] for k in ("local_id", "image", "subject")):
        raise ValueError("missing public source identifier")
    grade = row.get("dr_grade", "")
    if grade and (row["source"] != "EyePACS" or grade not in {"0", "1", "2", "3", "4"}):
        raise ValueError("only the official EyePACS labels supply DR grades in this index")
    return PublicFrame(
        row["source"],
        row["local_id"],
        row["image"],
        row["subject"],
        row["eye"],
        row["partition"],
        int(grade) if grade else None,
    )


def load_teacher_index(path: Path) -> list[PublicFrame]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames or []
        if len(columns) != len(set(columns)) or set(columns) not in (
            set(PUBLIC_FIELDS),
            set(PUBLIC_FIELDS[:-1]),
        ):
            raise ValueError("unexpected teacher image index fields")
        records = []
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError("teacher row length differs from its header")
            records.append(parse_frame(row))
    validate_teacher_rows(path.parent, records)
    return records


def validate_teacher_rows(root: Path, records: list[PublicFrame]) -> None:
    if not records:
        raise ValueError("empty teacher image corpus")
    ids: set[tuple[str, str]] = set()
    groups: dict[tuple[str, str], str] = {}
    assets: set[Path] = set()
    for frame in records:
        key = frame.source, frame.local_id
        asset = relative_file(root, frame.image)
        if key in ids or asset in assets:
            raise ValueError("repeated teacher photograph")
        ids.add(key)
        assets.add(asset)
        group = frame.source, frame.subject
        if (
            frame.partition in {"adapt", "validation"}
            and groups.setdefault(group, frame.partition) != frame.partition
        ):
            raise ValueError("a subject's eyes span multiple teacher partitions")


class PublicTrainingFrames(Dataset[dict[str, Tensor]]):
    def __init__(self, index: Path, partition: str, size: int) -> None:
        if partition not in {"adapt", "validation"} or size <= 0:
            raise ValueError("choose an assigned teacher partition and a positive image size")
        self.root = index.parent
        self.size = size
        self.rows = [r for r in load_teacher_index(index) if r.partition == partition]
        if not self.rows:
            raise ValueError("no images assigned to this teacher partition")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        row = self.rows[index]
        with Image.open(relative_file(self.root, row.image)) as image:
            pixels = np.asarray(
                image.convert("RGB").resize((self.size, self.size), Image.Resampling.BILINEAR)
            ).copy()
        return {
            "image": torch.from_numpy(pixels).permute(2, 0, 1).float() / 255,
            "dr_grade": torch.tensor(row.dr_grade if row.dr_grade is not None else -1),
            "has_dr_grade": torch.tensor(row.dr_grade is not None),
        }


@dataclass(frozen=True)
class ImageStatistics:
    count: int
    min_width: int
    max_width: int
    min_height: int
    max_height: int
    total_pixels: int
    channel_mean: tuple[float, float, float]
    channel_std: tuple[float, float, float]


class PixelMoments:
    def __init__(self) -> None:
        self.pixels = 0
        self.centroid = np.zeros(3, dtype=np.float64)
        self.squares = np.zeros(3, dtype=np.float64)
        self.widths: list[int] = []
        self.heights: list[int] = []

    def observe(self, source: Image.Image) -> None:
        array = np.asarray(source.convert("RGB"), dtype=float) / 255
        values = array.reshape(-1, 3)
        size = len(values)
        mean = values.mean(0)
        delta = mean - self.centroid
        total = self.pixels + size
        pooled = self.pixels * size / total
        self.squares += ((values - mean) ** 2).sum(0) + delta**2 * pooled
        self.centroid += delta * size / total
        self.pixels = total
        self.widths.append(source.width)
        self.heights.append(source.height)

    def finish(self) -> ImageStatistics:
        if not self.pixels:
            raise ValueError("no images available for corpus statistics")
        std = (self.squares / self.pixels) ** 0.5
        return ImageStatistics(
            len(self.widths),
            min(self.widths),
            max(self.widths),
            min(self.heights),
            max(self.heights),
            self.pixels,
            (float(self.centroid[0]), float(self.centroid[1]), float(self.centroid[2])),
            (float(std[0]), float(std[1]), float(std[2])),
        )


def teacher_inventory(index: Path, inspect: bool) -> dict[str, Any]:
    rows = load_teacher_index(index)
    groups: dict[tuple[str, str], list[PublicFrame]] = defaultdict(list)
    for frame in rows:
        groups[frame.source, frame.partition].append(frame)
    fingerprints: set[str] = set()
    cells = []
    for (source, split), group in sorted(groups.items()):
        counts = Counter(frame.eye for frame in group)
        report: dict[str, Any] = {
            "source": source,
            "partition": split,
            "photographs": len(group),
            ("examinations" if source == "Messidor-2" else "subjects"): len(
                {frame.subject for frame in group}
            ),
            "laterality": dict(counts),
            "grouping_unit": "examination pair" if source == "Messidor-2" else "source subject",
            "dr_grades": dict(
                sorted(Counter(str(r.dr_grade) for r in group if r.dr_grade is not None).items())
            ),
            "ungraded_images": sum(r.dr_grade is None for r in group),
        }
        if inspect:
            moments = PixelMoments()
            for frame in group:
                with Image.open(relative_file(index.parent, frame.image)) as opened:
                    rgb = opened.convert("RGB")
                    fingerprint = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
                    if fingerprint in fingerprints:
                        raise ValueError("repeated pixels in the adaptation corpus")
                    fingerprints.add(fingerprint)
                    moments.observe(rgb)
            report["image_statistics"] = asdict(moments.finish())
        cells.append(report)
    adapted = [r for r in rows if r.partition == "adapt"]
    return {
        "index_sha256": digest_file(index),
        "cells": cells,
        "adaptation_count": len(adapted),
        "covers_both_sources": {f.source for f in adapted} == set(SOURCES),
        "matches_reported_count": len(adapted) == 50000,
    }

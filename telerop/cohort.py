from __future__ import annotations

import csv
import hashlib
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import Iterable, Mapping, Sequence

from PIL import Image

INTERNAL = frozenset(f"NICU-{letter}" for letter in "ABCDE")
EXTERNAL = frozenset(("NICU-F", "NICU-G"))
SPLITS = ("train", "validation", "test")
COLUMNS = (
    "site",
    "subject",
    "photo",
    "image",
    "stage",
    "zone",
    "plus",
    "split",
    "mask",
    "prompt",
    "report",
    "landmarks",
    "device",
)
REQUIRED = frozenset(("site", "subject", "photo", "image", "stage", "zone", "plus"))


def relative_file(root: Path, entry: str) -> Path:
    key = PurePosixPath(entry)
    if not entry or key.is_absolute() or ".." in key.parts or "\\" in entry or ":" in entry:
        raise ValueError("asset name must be a relative path in the cohort")
    path = (root / key).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("asset escapes the cohort directory")
    return path


def index_value(value: str, low: int, high: int, field: str) -> int:
    if not value.isascii() or not value.isdigit():
        raise ValueError(f"expected a numeric {field}")
    result = int(value)
    if not low <= result <= high:
        raise ValueError(f"{field} outside annotation levels")
    return result


def clinical_grade(raw: str, name: str, levels: Mapping[str, int], low: int, high: int) -> int:
    value = raw.strip().casefold().replace("‑", "-").replace("–", "-")
    if name == "zone":
        value = value.removeprefix("zone ").strip()
    if value in levels:
        return levels[value]
    return index_value(value, low, high, name)


@dataclass(frozen=True)
class Photograph:
    site: str
    subject: str
    photo: str
    image: str
    stage: int
    zone: int
    plus: int
    split: str
    mask: str
    prompt: str
    report: str
    landmarks: str
    device: str = ""

    @property
    def referral(self) -> int:
        return int(self.stage >= 3 or self.plus == 2)

    @classmethod
    def parse(cls, row: Mapping[str, str]) -> Photograph:
        if any(row.get(key) is None for key in REQUIRED):
            raise ValueError("incomplete photograph row")
        if not all(row[key].strip() for key in ("subject", "photo", "image")):
            raise ValueError("each image needs study-local subject and photograph codes")
        site = row["site"].strip()
        split = row.get("split", "").strip()
        if site in EXTERNAL and not split:
            split = "external"
        if site in EXTERNAL:
            if split != "external":
                raise ValueError("external centers must be held out")
        elif site not in INTERNAL or split not in (*SPLITS, ""):
            raise ValueError("unknown internal site or partition")
        return cls(
            site,
            row["subject"],
            row["photo"],
            row["image"],
            index_value(row["stage"].strip().casefold().removeprefix("stage ").strip(), 0, 5, "stage"),
            clinical_grade(row["zone"], "zone", {"i": 1, "ii": 2, "iii": 3}, 1, 3),
            clinical_grade(row["plus"], "plus disease", {"none": 0, "pre-plus": 1, "plus": 2}, 0, 2),
            split,
            row.get("mask", ""),
            row.get("prompt", ""),
            row.get("report", ""),
            row.get("landmarks", ""),
            row.get("device", "").strip(),
        )


def check_isolation(rows: Sequence[Photograph]) -> None:
    assignments: dict[str, tuple[str, str]] = {}
    photos: set[str] = set()
    assets: set[str] = set()
    for row in rows:
        location = (row.site, row.split)
        if assignments.setdefault(row.subject, location) != location:
            raise ValueError("subject assigned to multiple centers or splits")
        image = str(PurePosixPath(row.image))
        if row.photo in photos or image in assets:
            raise ValueError("duplicate photograph identifier or asset")
        photos.add(row.photo)
        assets.add(image)


def read_manifest(path: Path) -> list[Photograph]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames or []
        if not REQUIRED <= set(columns) or not set(columns) <= set(COLUMNS):
            raise ValueError("cohort manifest columns differ from the schema")
        if len(columns) != len(set(columns)):
            raise ValueError("cohort manifest has duplicate columns")
        records = []
        for fields in reader:
            if None in fields or any(value is None for value in fields.values()):
                raise ValueError("cohort row length differs from its header")
            records.append(Photograph.parse(fields))
    if not records:
        raise ValueError("empty cohort")
    check_isolation(records)
    for row in records:
        for asset in (row.image, row.mask, row.landmarks):
            if asset:
                relative_file(path.parent, asset)
    return records


def quotas(total: int) -> tuple[int, int, int]:
    if total <= 0:
        raise ValueError("empty site")
    fractions = (0.70, 0.15, 0.15)
    exact = [total * x for x in fractions]
    parts = [math.floor(x) for x in exact]
    priority = sorted(range(3), key=lambda i: exact[i] - parts[i], reverse=True)
    for i in priority[: total - sum(parts)]:
        parts[i] += 1
    return parts[0], parts[1], parts[2]


def partition_patients(rows: Sequence[Photograph], seed: int) -> list[Photograph]:
    check_isolation(rows)
    grouped: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        if row.site in INTERNAL:
            if row.split:
                raise ValueError("expected unpartitioned internal photographs")
            grouped[row.site].add(row.subject)
    assignment: dict[str, str] = {}
    for site, subjects in sorted(grouped.items()):
        ordered = sorted(subjects)
        rng = random.Random(f"{seed}/{site}")
        rng.shuffle(ordered)
        offset = 0
        for split, count in zip(SPLITS, quotas(len(ordered))):
            for subject in ordered[offset : offset + count]:
                assignment[subject] = split
            offset += count
    return [replace(row, split=assignment[row.subject]) if row.site in INTERNAL else row for row in rows]


def write_manifest(path: Path, rows: Iterable[Photograph]) -> None:
    from dataclasses import asdict

    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(asdict(row) for row in rows)


@dataclass(frozen=True)
class CohortCell:
    site: str
    split: str
    photographs: int
    subjects: int
    referral_images: int
    annotated_masks: int
    stage_counts: tuple[int, ...]


def describe(rows: Sequence[Photograph]) -> list[CohortCell]:
    cells: dict[tuple[str, str], list[Photograph]] = defaultdict(list)
    for row in rows:
        cells[row.site, row.split].append(row)
    result = []
    for (site, split), group in sorted(cells.items()):
        stages = Counter(row.stage for row in group)
        result.append(
            CohortCell(
                site,
                split,
                len(group),
                len({r.subject for r in group}),
                sum(r.referral for r in group),
                sum(bool(r.mask) for r in group),
                tuple(stages[i] for i in range(6)),
            )
        )
    return result


def verify_assets(root: Path, rows: Sequence[Photograph]) -> None:
    fingerprints: set[bytes] = set()
    for row in rows:
        image = relative_file(root, row.image)
        with Image.open(image) as opened:
            pixels = opened.convert("RGB")
            shape = pixels.size
            digest = hashlib.sha256(str(shape).encode() + pixels.tobytes()).digest()
        if digest in fingerprints:
            raise ValueError("pixel duplicate among separately indexed photographs")
        fingerprints.add(digest)
        if row.mask:
            with Image.open(relative_file(root, row.mask)) as mask:
                if mask.size != shape:
                    raise ValueError("mask coordinates do not match the photograph")
                mask.verify()

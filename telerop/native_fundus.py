from __future__ import annotations

import csv
import hashlib
import io
import os
import re
import tempfile
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Iterator, Sequence, TextIO
from zipfile import ZipFile

import openpyxl
import xlrd

from .teacher_cohort import PUBLIC_FIELDS, PublicFrame, validate_teacher_rows


@contextmanager
def label_text(path: Path) -> Iterator[TextIO]:
    if path.suffix.casefold() == ".zip":
        with ZipFile(path) as archive:
            labels = [name for name in archive.namelist() if Path(name).name == "trainLabels.csv"]
            if len(labels) != 1:
                raise ValueError("expected one trainLabels.csv in the EyePACS label archive")
            with (
                archive.open(labels[0]) as member,
                io.TextIOWrapper(member, encoding="utf-8-sig", newline="") as stream,
            ):
                yield stream
    else:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            yield stream


def eyepacs_eye(identifier: str) -> tuple[str, str]:
    match = re.fullmatch(r"([0-9]+)_(left|right)", identifier)
    if not match:
        raise ValueError("expected an EyePACS subject number followed by left or right")
    return match.group(1), match.group(2)


def eyepacs_labels(path: Path) -> dict[str, int]:
    result = {}
    with label_text(path) as stream:
        reader = csv.DictReader(stream)
        if sorted(reader.fieldnames or ()) != ["image", "level"]:
            raise ValueError("expected the image and level columns from trainLabels.csv")
        for row in reader:
            identifier = row["image"]
            if not identifier or row["level"] not in {"0", "1", "2", "3", "4"} or None in row:
                raise ValueError("invalid EyePACS label row")
            eyepacs_eye(identifier)
            if identifier in result:
                raise ValueError("repeated EyePACS image in the label table")
            result[identifier] = int(row["level"])
    if not result:
        raise ValueError("empty EyePACS label table")
    return result


def image_paths(folder: Path, base: Path, suffixes: tuple[str, ...]) -> dict[str, str]:
    if not folder.is_dir() or not folder.resolve().is_relative_to(base.resolve()):
        raise ValueError("choose an existing image directory below the output index's directory")
    assets = {}
    for path in folder.rglob("*"):
        if path.suffix.casefold() not in suffixes or not path.is_file():
            continue
        name = path.name.casefold()
        if name in assets:
            raise ValueError("duplicate image basename inside the source directory")
        if not path.resolve().is_relative_to(base.resolve()):
            raise ValueError("image resolves outside the corpus root")
        assets[name] = path.resolve().relative_to(base.resolve()).as_posix()
    if not assets:
        raise ValueError("no supported image files in the source directory")
    return assets


def eyepacs_frames(folder: Path, base: Path, labels: dict[str, int] | None) -> list[PublicFrame]:
    assets = image_paths(folder, base, (".jpeg", ".jpg"))
    rows = []
    seen = set()
    for filename, image in sorted(assets.items()):
        identifier = Path(filename).stem
        subject, eye = eyepacs_eye(identifier)
        if identifier in seen:
            raise ValueError("two EyePACS assets identify the same eye")
        seen.add(identifier)
        if labels is not None and identifier not in labels:
            raise ValueError("a training image is absent from the EyePACS grading table")
        level = labels[identifier] if labels is not None else None
        rows.append(PublicFrame("EyePACS", identifier, image, subject, eye, "unassigned", level))
    if labels is not None and seen != labels.keys():
        raise ValueError("missing images listed in the EyePACS training labels")
    return rows


def spreadsheet_rows(path: Path, sheet: str | None) -> Iterator[Sequence[object]]:
    extension = path.suffix.casefold()
    if extension in {".csv", ".tsv"}:
        if sheet is not None:
            raise ValueError("sheet selection requires an Excel workbook")
        with path.open(encoding="utf-8-sig", newline="") as stream:
            sample = next((line for line in stream if line.strip()), "")
            stream.seek(0)
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
            yield from csv.reader(stream, dialect=dialect)
        return
    if extension == ".xlsx":
        book = openpyxl.load_workbook(path, read_only=True, data_only=True)
        try:
            worksheet = book[sheet] if sheet is not None else book.worksheets[0]
            yield from worksheet.values
        finally:
            book.close()
        return
    if extension == ".xls":
        legacy = xlrd.open_workbook(path, on_demand=True)
        try:
            tab = legacy.sheet_by_name(sheet) if sheet is not None else legacy.sheet_by_index(0)
            for i in range(tab.nrows):
                yield tab.row_values(i)
        finally:
            legacy.release_resources()
        return
    raise ValueError("pairing table must be XLS, XLSX, CSV or TSV")


def normalized_cell(cell: object) -> str:
    return str(cell).strip() if cell is not None else ""


def messidor_pairs(path: Path, left: str, right: str, sheet: str | None) -> Iterator[tuple[str, str]]:
    rows = (row for row in spreadsheet_rows(path, sheet) if any(normalized_cell(c) for c in row))
    header = [normalized_cell(cell).casefold() for cell in next(rows, ())]
    names = [left.strip().casefold(), right.strip().casefold()]
    if names[0] == names[1] or any(not n or header.count(n) != 1 for n in names):
        raise ValueError(
            "supply two distinct left-eye and right-eye column names from the pairing table"
        )
    a, b = (header.index(n) for n in names)
    for row in rows:
        if len(row) <= max(a, b):
            raise ValueError("incomplete Messidor-2 pair")
        pair = tuple(normalized_cell(row[i]) for i in (a, b))
        if any(not v or Path(v).name != v or "\\" in v or ":" in v for v in pair):
            raise ValueError("pair must contain two image basenames")
        yield pair[0], pair[1]


def messidor_frames(
    folder: Path, base: Path, pairs: Path, left: str, right: str, sheet: str | None
) -> list[PublicFrame]:
    files = image_paths(folder, base, (".png", ".jpg", ".jpeg"))
    stems: dict[str, list[str]] = defaultdict(list)
    for basename in files:
        stems[Path(basename).stem].append(basename)
    seen = set()
    rows = []
    for pair in messidor_pairs(pairs, left, right, sheet):
        resolved = []
        for filename in pair:
            name = filename.casefold()
            if name not in files:
                alternatives = stems.get(name, [])
                if len(alternatives) != 1:
                    raise ValueError("a Messidor-2 paired image is missing or ambiguous")
                name = alternatives[0]
            resolved.append(name)
        key = hashlib.sha256("\0".join(resolved).encode()).hexdigest()
        for eye, name in zip(("left", "right"), resolved):
            if name in seen:
                raise ValueError("a Messidor-2 image occurs more than once in the pairing table")
            seen.add(name)
            rows.append(
                PublicFrame("Messidor-2", Path(files[name]).name, files[name], key, eye, "unassigned")
            )
    if seen != files.keys():
        raise ValueError("unpaired retinal images in the Messidor-2 image directory")
    return rows


def assign_roster(rows: Sequence[PublicFrame], roster: Path) -> list[PublicFrame]:
    available = {(r.source, r.local_id) for r in rows}
    selected = {}
    with roster.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if sorted(reader.fieldnames or ()) != ["local_id", "partition", "source"]:
            raise ValueError("selection roster requires source, local_id and partition")
        for item in reader:
            key = item["source"], item["local_id"]
            if key not in available or key in selected or None in item:
                raise ValueError("unknown or repeated image in the selection roster")
            if item["partition"] not in {"adapt", "validation", "exclude"}:
                raise ValueError("invalid requested teacher partition")
            selected[key] = item["partition"]
    return [replace(r, partition=selected.get((r.source, r.local_id), "unassigned")) for r in rows]


def prepare_public_index(
    output: Path,
    eyepacs_train: Path | None,
    labels: Path | None,
    eyepacs_ungraded: Path | None,
    messidor: Path | None,
    pairs: Path | None,
    left: str,
    right: str,
    sheet: str | None,
    roster: Path | None,
) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError(output.name)
    if (eyepacs_train is None) != (labels is None) or (messidor is None) != (pairs is None):
        raise ValueError("provide each source directory together with its label or pairing table")
    rows = []
    if eyepacs_train is not None and labels is not None:
        rows.extend(eyepacs_frames(eyepacs_train, output.parent, eyepacs_labels(labels)))
    if eyepacs_ungraded is not None:
        rows.extend(eyepacs_frames(eyepacs_ungraded, output.parent, None))
    if messidor is not None and pairs is not None:
        rows.extend(messidor_frames(messidor, output.parent, pairs, left, right, sheet))
    if roster is not None:
        rows = assign_roster(rows, roster)
    validate_teacher_rows(output.parent, rows)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=output.parent, delete=False
    ) as stream:
        temporary = Path(stream.name)
        try:
            writer = csv.DictWriter(stream, fieldnames=PUBLIC_FIELDS)
            writer.writeheader()
            writer.writerows(asdict(row) for row in rows)
            stream.flush()
            os.link(temporary, output)
        finally:
            temporary.unlink(missing_ok=True)
    return {
        "images": len(rows),
        "sources": dict(Counter(r.source for r in rows)),
        "partitions": dict(Counter(r.partition for r in rows)),
    }

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image

from .agreement import (
    ExpertFeature,
    clinical_alignment,
    faithfulness,
    likert,
    select_attribution_threshold,
)
from .anatomy import Landmarks
from .centerlines import binary_mask, measure_branches, zone_profiles
from .cohort import describe, read_manifest, verify_assets
from .diagnostics import observed_convergence
from .lexicon import rank_terms
from .site_roster import site_comparison
from .storage import digest_file


def geometry_report(mask: Path, landmarks: Path, kinds: Path | None) -> dict[str, Any]:
    with Image.open(mask) as source:
        vessel = binary_mask(np.asarray(source.convert("L")))
    disc = Landmarks.read(landmarks)
    atlas = disc.zones(*vessel.shape)
    types = None
    if kinds is not None:
        with Image.open(kinds) as source:
            types = np.asarray(source.convert("L"), dtype=np.int64)
    measured = measure_branches(vessel, atlas, types)
    return {
        "coordinate_unit": "input pixels",
        "inner_radius": disc.inner_radius,
        "landmark_fallback": disc.fallback,
        "zone_weight": disc.zone_weight,
        "branches": len(measured),
        "zones": [asdict(v) for v in zone_profiles(vessel, atlas, measured)],
    }


def cohort_report(manifest: Path, inspect_pixels: bool) -> dict[str, Any]:
    rows = read_manifest(manifest)
    if inspect_pixels:
        verify_assets(manifest.parent, rows)
    return {
        "manifest_sha256": digest_file(manifest),
        "cells": [asdict(cell) for cell in describe(rows)],
        "paper_cohort": site_comparison(rows),
    }


def feature_cases(raw: Sequence[Sequence[dict[str, Any]]]) -> list[list[ExpertFeature]]:
    return [
        [
            ExpertFeature(float(item["score"]), float(item["coverage"]), tuple(item["votes"]))
            for item in case
        ]
        for case in raw
    ]


def reader_report(path: Path, tune_on_validation: bool = False) -> dict[str, Any]:
    data = json.loads(path.read_text())
    test = feature_cases(data["test"])
    threshold = 0.15
    if tune_on_validation:
        validation = feature_cases(data["validation"])
        threshold = select_attribution_threshold([v for case in validation for v in case], "validation")
    alignment = clinical_alignment(test, threshold)
    ratings = likert(data["ratings"])
    return {
        "attribution_threshold": threshold,
        "alignment": asdict(alignment),
        "alignment_rate": alignment.rate,
        "ratings": asdict(ratings),
        "faithfulness": faithfulness(data["attributions"], data["masked_score_changes"]),
    }


def term_report(path: Path, limit: int) -> list[dict[str, Any]]:
    if limit < 1:
        raise ValueError("term limit must be positive")
    with path.open(encoding="utf-8") as stream:
        selected = rank_terms(stream)[:limit]
    return [{"term": term, "tf_idf": score} for term, score in selected]


def convergence_report(path: Path) -> dict[str, object]:
    observations = json.loads(path.read_text())
    return observed_convergence(
        [r["round"] for r in observations], [r["accuracy"] for r in observations], [0.85, 0.87]
    )

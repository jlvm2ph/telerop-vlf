from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, replace
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

from .centerlines import Pixel, VesselBranch


@dataclass(frozen=True)
class BranchEvidence:
    width: float
    variation: float
    junctions: float
    redness: float

    @classmethod
    def measure(cls, branch: VesselBranch, rgb: NDArray[np.float64]) -> BranchEvidence:
        coords = np.asarray(branch.segment.pixels)
        y, x = coords[:, 0], coords[:, 1]
        pixels = rgb[y, x]
        luminance = pixels.mean(axis=1)
        chroma = (pixels[:, 0] - pixels[:, 2]) / np.maximum(1e-6, pixels.sum(axis=1))
        variation = np.std(luminance) / max(float(luminance.mean()), 1e-6)
        ends = int(branch.segment.start_degree > 2) + int(branch.segment.end_degree > 2)
        return cls(branch.width, float(variation), float(ends), float(np.median(chroma)))


def centered_rank(values: Sequence[float]) -> NDArray[np.float64]:
    array = np.asarray(values, dtype=float)
    ordered = np.sort(array)
    left = np.searchsorted(ordered, array, side="left")
    right = np.searchsorted(ordered, array, side="right")
    return ((left + right) / 2) / len(ordered) - 0.5


def connected_scores(
    branches: Sequence[VesselBranch], initial: NDArray[np.float64]
) -> NDArray[np.float64]:
    junctions: dict[Pixel, list[int]] = defaultdict(list)
    for index, branch in enumerate(branches):
        junctions[branch.segment.pixels[0]].append(index)
        junctions[branch.segment.pixels[-1]].append(index)
    scores = initial.copy()
    for index, branch in enumerate(branches):
        start, end = branch.segment.pixels[0], branch.segment.pixels[-1]
        adjacent = sorted((set(junctions[start]) | set(junctions[end])) - {index})
        if not adjacent:
            continue
        similar = [j for j in adjacent if abs(math.log(branch.width / branches[j].width)) <= 0.35]
        if similar:
            scores[index] = 0.8 * initial[index] + 0.2 * float(initial[similar].mean())
    return scores


def classify_branches(
    branches: list[VesselBranch], image: NDArray[np.float64], margin: float = 0.04
) -> list[VesselBranch]:
    if image.ndim != 3 or image.shape[-1] != 3 or not np.isfinite(image).all():
        raise ValueError("vessel classification needs a finite RGB field")
    if len(branches) < 2:
        return branches.copy()
    features = [BranchEvidence.measure(branch, image) for branch in branches]
    caliber = centered_rank([x.width for x in features])
    topology = centered_rank([x.junctions for x in features])
    color = centered_rank([x.redness for x in features])
    variation = centered_rank([x.variation for x in features])
    initial = -0.65 * caliber + 0.20 * topology + 0.10 * color + 0.05 * variation
    scores = connected_scores(branches, initial)
    result = []
    for branch, score in zip(branches, scores):
        if branch.vessel_type or abs(score) <= margin:
            result.append(branch)
        else:
            result.append(
                replace(branch, vessel_type=1 if score > 0 else 2, origin="geometric estimate")
            )
    return result

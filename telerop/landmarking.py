from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from .anatomy import Landmarks, Point

Map = NDArray[np.float64]


@dataclass(frozen=True)
class Circle:
    center: Point
    radius: float
    score: float


def unit_map(values: Map) -> Map:
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("expected a finite two-dimensional score map")
    low, high = float(values.min()), float(values.max())
    if high == low:
        return np.zeros_like(values, dtype=float)
    return (values.astype(float) - low) / (high - low)


def green_channel(image: Map) -> Map:
    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError("landmark input must have three color channels")
    return unit_map(image[..., 1])


def gradient_votes(plane: Map, radius: int, quantile: float) -> Map:
    if radius < 1 or not 0 < quantile < 1:
        raise ValueError("invalid Hough configuration")
    gy = ndimage.sobel(plane, axis=0)
    gx = ndimage.sobel(plane, axis=1)
    magnitude = np.hypot(gy, gx)
    nonzero = magnitude[magnitude > 0]
    if not nonzero.size:
        return np.zeros_like(plane, dtype=float)
    y, x = np.nonzero(magnitude >= np.quantile(nonzero, quantile))
    lengths = magnitude[y, x]
    cy = np.rint(y + gy[y, x] * radius / lengths).astype(int)
    cx = np.rint(x + gx[y, x] * radius / lengths).astype(int)
    inside = (cy >= 0) & (cy < plane.shape[0]) & (cx >= 0) & (cx < plane.shape[1])
    accumulator = np.zeros_like(plane)
    np.add.at(accumulator, (cy[inside], cx[inside]), lengths[inside])
    return np.asarray(
        ndimage.gaussian_filter(accumulator / (2 * math.pi * radius), max(1, radius / 8)),
        dtype=np.float64,
    )


def estimate_disc(image: Map, learned: Map, radii: Sequence[int], learned_weight: float = 0.5) -> Circle:
    plane = green_channel(image)
    prior = unit_map(learned)
    if plane.shape != prior.shape or not radii:
        raise ValueError("disc detector and photograph must share pixel coordinates")
    if not 0 < learned_weight < 1:
        raise ValueError("both learned and circular evidence must contribute")
    votes = np.stack([gradient_votes(plane, r, 0.8) for r in radii])
    peak = float(votes.max())
    if peak == 0:
        raise ValueError("no circular gradient evidence for disc radius")
    scores = (1 - learned_weight) * votes / peak + learned_weight * prior[None]
    scale, y, x = np.unravel_index(scores.argmax(), scores.shape)
    return Circle((float(x), float(y)), float(radii[int(scale)]), float(scores[scale, y, x]))


def local_center(heatmap: Map, window: int = 2) -> Point:
    probability = np.asarray(heatmap, dtype=float)
    if probability.ndim != 2 or not np.isfinite(probability).all():
        raise ValueError("expected a finite landmark heatmap")
    if window < 0 or probability.min() < 0 or probability.max() <= 0:
        raise ValueError("invalid peak neighborhood")
    y, x = np.unravel_index(probability.argmax(), probability.shape)
    y0, x0 = max(0, y - window), max(0, x - window)
    local = probability[y0 : y + window + 1, x0 : x + window + 1]
    yy, xx = np.indices(local.shape)
    return float((xx * local).sum() / local.sum() + x0), float((yy * local).sum() / local.sum() + y0)


def locate(
    image: Map,
    disc_map: Map,
    fovea_map: Map,
    confidence: float,
    nasal: Point | None,
    radii: Sequence[int],
) -> Landmarks:
    if disc_map.shape != fovea_map.shape:
        raise ValueError("disc and fovea heatmaps must align")
    disc = estimate_disc(image, disc_map, radii)
    fovea = local_center(fovea_map) if confidence >= 0.7 else None
    return Landmarks(disc.center, 2 * disc.radius, fovea, confidence, nasal)

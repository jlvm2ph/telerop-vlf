from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

Point = tuple[float, float]
Plane = NDArray[np.float64]
Labels = NDArray[np.int64]


def point(value: list[float]) -> Point:
    if len(value) != 2 or not all(math.isfinite(x) for x in value):
        raise ValueError("landmark requires two finite pixel coordinates")
    return float(value[0]), float(value[1])


@dataclass(frozen=True)
class Landmarks:
    disc: Point
    diameter: float
    fovea: Point | None
    confidence: float
    nasal_ora: Point | None

    def __post_init__(self) -> None:
        if not math.isfinite(self.diameter) or self.diameter <= 0:
            raise ValueError("invalid optic disc diameter")
        if not 0 <= self.confidence <= 1:
            raise ValueError("invalid foveal confidence")

    @classmethod
    def read(cls, path: Path) -> Landmarks:
        raw = json.loads(path.read_text())
        return cls(
            point(raw["disc"]),
            float(raw["diameter"]),
            point(raw["fovea"]) if raw["fovea"] is not None else None,
            float(raw["confidence"]),
            point(raw["nasal_ora"]) if raw["nasal_ora"] is not None else None,
        )

    @property
    def fallback(self) -> bool:
        return self.fovea is None or self.confidence < 0.7

    @property
    def zone_weight(self) -> float:
        return 0.5 if self.fallback else 1.0

    @property
    def inner_radius(self) -> float:
        if self.fovea is None or self.fallback:
            return 5 * self.diameter
        return 2 * math.dist(self.disc, self.fovea)

    def zones(self, height: int, width: int) -> Labels:
        if height <= 0 or width <= 0:
            raise ValueError("image dimensions must be positive")
        y, x = np.ogrid[:height, :width]
        dx, dy = x - self.disc[0], y - self.disc[1]
        distance = np.hypot(dx, dy)
        result = np.zeros((height, width), dtype=np.int64)
        inner = self.inner_radius
        result[distance <= inner] = 1
        if self.nasal_ora is None:
            return result
        outer = math.dist(self.disc, self.nasal_ora)
        if outer <= inner:
            raise ValueError("nasal landmark lies within zone I")
        nasal_x = self.nasal_ora[0] - self.disc[0]
        nasal_y = self.nasal_ora[1] - self.disc[1]
        result[(distance > inner) & (distance <= outer)] = 2
        temporal = dx * nasal_x + dy * nasal_y < 0
        result[(distance > outer) & temporal] = 3
        return result

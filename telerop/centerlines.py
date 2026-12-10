from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import pairwise
from typing import Iterator

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

Pixel = tuple[int, int]
Edge = tuple[Pixel, Pixel]
Binary = NDArray[np.bool_]
FloatMap = NDArray[np.float64]


def binary_mask(mask: NDArray[np.generic]) -> Binary:
    array = np.asarray(mask)
    if array.ndim != 2 or min(array.shape) == 0:
        raise ValueError("vessel mask must be a nonempty plane")
    if not np.isfinite(array).all():
        raise ValueError("non-finite value in vessel mask")
    return np.asarray(array != 0, dtype=bool)


def thin(mask: Binary) -> Binary:
    active = np.pad(binary_mask(mask), 1)
    while True:
        changed = False
        for phase in range(2):
            core = active[1:-1, 1:-1]
            north = active[:-2, 1:-1]
            east = active[1:-1, 2:]
            south = active[2:, 1:-1]
            west = active[1:-1, :-2]
            ring = [
                north,
                active[:-2, 2:],
                east,
                active[2:, 2:],
                south,
                active[2:, :-2],
                west,
                active[:-2, :-2],
            ]
            count = np.sum(ring, axis=0)
            rises = np.sum([~u & v for u, v in zip(ring, ring[1:] + ring[:1])], axis=0)
            if phase == 0:
                preserve = (north & east & south) | (east & south & west)
            else:
                preserve = (north & east & west) | (north & south & west)
            remove = core & (count >= 2) & (count <= 6) & (rises == 1) & ~preserve
            if np.any(remove):
                core[remove] = False
                changed = True
        if not changed:
            return active[1:-1, 1:-1].copy()


def neighbors(pixel: Pixel, occupied: set[Pixel]) -> tuple[Pixel, ...]:
    y, x = pixel
    adjacent = []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            other = (y + dy, x + dx)
            if other == pixel or other not in occupied:
                continue
            if dy and dx and ((y + dy, x) in occupied or (y, x + dx) in occupied):
                continue
            adjacent.append(other)
    return tuple(adjacent)


def edge(left: Pixel, right: Pixel) -> Edge:
    return (left, right) if left < right else (right, left)


@dataclass(frozen=True)
class Segment:
    pixels: tuple[Pixel, ...]
    start_degree: int
    end_degree: int

    @property
    def arc(self) -> float:
        return sum(math.dist(a, b) for a, b in pairwise(self.pixels))

    @property
    def chord(self) -> float:
        return math.dist(self.pixels[0], self.pixels[-1])

    @property
    def tortuosity(self) -> float | None:
        chord = self.chord
        if chord == 0:
            return None
        return max(0.0, self.arc / chord - 1)

    def tangent(self, i: int, radius: int = 2) -> tuple[float, float] | None:
        first = self.pixels[max(0, i - radius)]
        last = self.pixels[min(len(self.pixels) - 1, i + radius)]
        length = math.dist(first, last)
        if length == 0:
            return None
        return (last[0] - first[0]) / length, (last[1] - first[1]) / length


def trace(centerline_map: Binary) -> Iterator[Segment]:
    points = {tuple(map(int, p)) for p in np.argwhere(binary_mask(centerline_map))}
    occupied: set[Pixel] = {(p[0], p[1]) for p in points}
    adjacency = {p: neighbors(p, occupied) for p in occupied}
    sources = sorted(occupied, key=lambda p: (len(adjacency[p]) == 2, p))
    visited: set[Edge] = set()
    for start in sources:
        for first in adjacency[start]:
            initial = edge(start, first)
            if initial in visited:
                continue
            visited.add(initial)
            chain = [start, first]
            while len(adjacency[chain[-1]]) == 2 and chain[-1] != start:
                tail = chain[-1]
                a, b = adjacency[tail]
                dest = a if b == chain[-2] else b
                link = edge(tail, dest)
                if link in visited:
                    break
                visited.add(link)
                chain.append(dest)
            yield Segment(tuple(chain), len(adjacency[start]), len(adjacency[chain[-1]]))


def normal_width(
    mask: Binary, center: Pixel, direction: tuple[float, float], step: float = 0.25
) -> float:
    if not 0 < step <= 1:
        raise ValueError("sampling step must be at most one pixel")
    dy, dx = direction
    norm = math.hypot(dy, dx)
    if not norm:
        raise ValueError("centerline direction is singular")
    extent = math.ceil(math.hypot(*mask.shape))
    offsets = np.arange(0, extent + step, step)
    width = 0.0
    for sign in (-1.0, 1.0):
        y = center[0] - sign * dx * offsets / norm
        x = center[1] + sign * dy * offsets / norm
        intensity = ndimage.map_coordinates(
            mask, [y, x], order=1, output=np.float64, mode="grid-constant", cval=0
        )
        crossings = np.flatnonzero(intensity < 0.5)
        if not crossings.size:
            raise ValueError("unbounded cross-section")
        end = int(crossings[0])
        if end:
            before, after = intensity[end - 1 : end + 1]
            width += offsets[end - 1] + step * (before - 0.5) / (before - after)
    return width


@dataclass(frozen=True)
class VesselBranch:
    segment: Segment
    zone: int
    width: float
    vessel_type: int
    origin: str


def majority(values: list[int]) -> int:
    if not values:
        return 0
    counts = np.bincount(values)
    winners = np.flatnonzero(counts == counts.max())
    return int(winners[0]) if winners.size == 1 else 0


def measure_branches(
    mask: Binary,
    zones: NDArray[np.int64],
    vessel_types: NDArray[np.int64] | None = None,
    min_length: float = 3.0,
) -> list[VesselBranch]:
    if mask.shape != zones.shape or not np.isin(zones, (0, 1, 2, 3)).all():
        raise ValueError("zone atlas does not match the vessel field")
    if vessel_types is not None:
        if vessel_types.shape != mask.shape or not np.isin(vessel_types, (0, 1, 2)).all():
            raise ValueError("invalid artery and vein labels")
    result = []
    for segment in trace(thin(mask)):
        if segment.arc < min_length:
            continue
        samples = segment.pixels[1:-1]
        widths = []
        for index, pixel in enumerate(samples, start=1):
            tangent = segment.tangent(index)
            if tangent is not None:
                widths.append(normal_width(mask, pixel, tangent))
        if not widths:
            continue
        lines = [int(zones[p]) for p in samples if zones[p]]
        votes = (
            [] if vessel_types is None else [int(vessel_types[p]) for p in samples if vessel_types[p]]
        )
        vessel_type = majority(votes)
        origin = "annotated" if vessel_type else "unknown"
        result.append(
            VesselBranch(segment, majority(lines), float(np.mean(widths)), vessel_type, origin)
        )
    return result


@dataclass(frozen=True)
class ZoneProfile:
    zone: int
    area: int
    density: float | None
    segments: int
    tortuosity: float | None
    maximum_width: float | None
    avr: float | None


def average(values: list[float]) -> float | None:
    return float(np.mean(values)) if values else None


def zone_profiles(
    mask: Binary, atlas: NDArray[np.int64], branches: list[VesselBranch]
) -> tuple[ZoneProfile, ...]:
    profiles = []
    for z in (1, 2, 3):
        region = atlas == z
        area = int(region.sum())
        selected = [b for b in branches if b.zone == z]
        arteries = [b.width for b in selected if b.vessel_type == 1]
        veins = [b.width for b in selected if b.vessel_type == 2]
        denominator = average(veins)
        avr = float(np.mean(arteries)) / denominator if arteries and denominator else None
        values = [v for b in selected if (v := b.segment.tortuosity) is not None]
        profiles.append(
            ZoneProfile(
                z,
                area,
                float(mask[region].mean()) if area else None,
                len(selected),
                average(values),
                max((b.width for b in selected), default=None),
                avr,
            )
        )
    return tuple(profiles)

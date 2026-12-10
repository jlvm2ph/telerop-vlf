from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from scipy.special import gammaln, logsumexp

ORDERS = tuple(k / 4 for k in range(5, 257))


@dataclass(frozen=True)
class Event:
    purpose: str
    probability: float
    multiplier: float
    count: int

    def __post_init__(self) -> None:
        if self.purpose not in {"gradient", "norm", "quality", "monitor"}:
            raise ValueError("unknown release mechanism")
        if not 0 < self.probability <= 1:
            raise ValueError("invalid Poisson sampling probability")
        if self.multiplier <= 0 or not math.isfinite(self.multiplier):
            raise ValueError("invalid Gaussian multiplier")
        if self.count < 1:
            raise ValueError("event must have a positive step count")


@lru_cache(maxsize=4096)
def integer_moment(alpha: int, rate: float, sigma: float) -> float:
    if alpha < 1:
        raise ValueError("moment order below one")
    if alpha == 1:
        return 0.0
    if rate == 1:
        return alpha * (alpha - 1) / (2 * sigma**2)
    j = np.arange(alpha + 1, dtype=float)
    log_choose = gammaln(alpha + 1) - gammaln(j + 1) - gammaln(alpha - j + 1)
    terms = log_choose + j * math.log(rate) + (alpha - j) * math.log1p(-rate)
    terms += j * (j - 1) / (2 * sigma**2)
    return max(0.0, float(logsumexp(terms)))


@lru_cache(maxsize=512)
def profile(rate: float, sigma: float, orders: tuple[float, ...]) -> tuple[float, ...]:
    result = []
    for order in orders:
        if order <= 1 or not math.isfinite(order):
            raise ValueError("Renyi orders must exceed one")
        if rate == 1:
            result.append(order / (2 * sigma**2))
            continue
        low = math.floor(order)
        high = math.ceil(order)
        moment = integer_moment(low, rate, sigma)
        if low < high:
            upper = integer_moment(high, rate, sigma)
            moment += (order - low) * (upper - moment)
        result.append(moment / (order - 1))
    return tuple(result)


@dataclass(frozen=True)
class Bound:
    epsilon: float
    order: float
    delta: float


class Composition:
    def __init__(self, events: Iterable[Event] = (), orders: tuple[float, ...] = ORDERS) -> None:
        if not orders or min(orders) <= 1:
            raise ValueError("invalid accountant order grid")
        self.orders = orders
        self.events: list[Event] = []
        self.values = np.zeros(len(orders), dtype=float)
        for event in events:
            self.record(event)

    def record(self, event: Event) -> None:
        values = np.asarray(profile(event.probability, event.multiplier, self.orders))
        self.values += event.count * values
        if self.events:
            last = self.events[-1]
            if (last.purpose, last.probability, last.multiplier) == (
                event.purpose,
                event.probability,
                event.multiplier,
            ):
                self.events[-1] = Event(
                    last.purpose, last.probability, last.multiplier, last.count + event.count
                )
                return
        self.events.append(event)

    def bound(self, delta: float) -> Bound:
        if not 0 < delta < 1:
            raise ValueError("delta outside (0,1)")
        if not self.events:
            return Bound(0.0, self.orders[-1], delta)
        orders = np.asarray(self.orders)
        candidates = self.values - math.log(delta) / (orders - 1)
        optimum = int(np.argmin(candidates))
        return Bound(float(candidates[optimum]), self.orders[optimum], delta)

    def prospective(self, events: Iterable[Event], delta: float) -> Bound:
        preview = Composition(orders=self.orders)
        preview.events = self.events.copy()
        preview.values = self.values.copy()
        for event in events:
            preview.record(event)
        return preview.bound(delta)

    def dump(self) -> list[dict[str, Any]]:
        return [asdict(event) for event in self.events]

    @classmethod
    def restore(cls, entries: Sequence[Mapping[str, Any]]) -> Composition:
        return cls(Event(**row) for row in entries)


@dataclass(frozen=True)
class SitePlan:
    rate: float
    steps: int
    rounds: int
    validation_size: int
    adaptive: bool
    weighted: bool

    def __post_init__(self) -> None:
        if not 0 < self.rate <= 1 or self.steps < 1 or self.rounds < 1:
            raise ValueError("invalid site training horizon")
        if self.validation_size < 1:
            raise ValueError("validation cohort is empty")


@dataclass(frozen=True)
class NoisePlan:
    gradient: float
    summary: float
    quality: float

    def events(self, site: SitePlan, rounds: int = 1) -> list[Event]:
        count = rounds * site.steps
        releases = [Event("gradient", site.rate, self.gradient, count)]
        if site.adaptive:
            releases.append(Event("norm", 1.0, self.summary, rounds))
        if site.weighted:
            releases.append(Event("quality", 1.0, self.quality * site.validation_size, rounds))
        releases.append(Event("monitor", 1.0, self.quality * site.validation_size, rounds))
        return releases


def zcdp_gaussian_budget(releases: int, delta: float, epsilon: float) -> float:
    if releases <= 0 or not 0 < delta < 1 or epsilon <= 0:
        raise ValueError("invalid quality allocation")
    logdelta = -math.log(delta)
    root = epsilon / (math.sqrt(logdelta + epsilon) + math.sqrt(logdelta))
    return math.sqrt(releases / 2) / root


def calibrate(
    site: SitePlan,
    epsilon: float,
    delta: float,
    quality_epsilon: float,
    noise: float,
    summary: float,
    quality: float,
    adjustable: bool,
) -> NoisePlan:
    quality_required = (
        zcdp_gaussian_budget(site.rounds * (1 + int(site.weighted)), delta, quality_epsilon)
        / site.validation_size
    )
    if adjustable:
        quality = max(quality, quality_required)
    if quality < quality_required:
        raise ValueError("fixed quality noise exceeds reserved privacy allocation")
    ledger = Composition()

    def candidate(scale: float) -> NoisePlan:
        return NoisePlan(noise * scale, summary * scale, quality)

    def fits(plan: NoisePlan) -> bool:
        return ledger.prospective(plan.events(site, site.rounds), delta).epsilon <= epsilon

    if fits(candidate(1)):
        return candidate(1)
    if not adjustable:
        raise ValueError("reported fixed noise exceeds the requested budget for this cohort")
    lower, upper = 1.0, 2.0
    while not fits(candidate(upper)):
        if upper >= 2**24:
            raise ValueError("privacy budget cannot be certified on the selected order grid")
        lower, upper = upper, upper * 2
    for _ in range(36):
        middle = (lower + upper) / 2
        if fits(candidate(middle)):
            upper = middle
        else:
            lower = middle
    return candidate(upper)

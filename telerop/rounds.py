from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence

import torch
from torch import Tensor

from .accountant import Composition, NoisePlan, SitePlan, calibrate
from .aggregation import Server, State, difference, direct_mean, masses, shared_mean, snapshot
from .assessment import read_grades
from .budget_review import make_plan
from .cohort import INTERNAL, Photograph
from .diagnostics import Curve
from .lexicon import ClinicalLexicon
from .objective import RetinaTeacher, objective
from .photometry import RetinalFrames, collate
from .private_step import RandomDraws, norm_summary, private_quality, private_update
from .screen import TeleROP
from .settings import Protocol
from .storage import Monitor, RoundState


@dataclass(frozen=True)
class Center:
    site: str
    train: tuple[Photograph, ...]
    validation: tuple[Photograph, ...]
    plan: SitePlan
    noise: NoisePlan


def centers(rows: Sequence[Photograph], spec: Protocol) -> dict[str, Center]:
    sites = sorted({row.site for row in rows if row.site in INTERNAL})
    if len(sites) < 2:
        raise ValueError("a federation requires at least two internal centers")
    groups = {}
    for site in sites:
        train = tuple(row for row in rows if row.site == site and row.split == "train")
        valid = tuple(row for row in rows if row.site == site and row.split == "validation")
        dp = spec.privacy
        plan = make_plan(len(train), len(valid), spec)
        noise = calibrate(
            plan,
            dp.epsilon,
            dp.delta,
            dp.quality_epsilon,
            dp.noise,
            dp.summary_noise,
            dp.quality_noise,
            dp.calibration,
        )
        groups[site] = Center(site, train, valid, plan, noise)
    return groups


def learning_rate(spec: Protocol, index: int) -> float:
    if not 0 <= index < spec.learning.rounds:
        raise ValueError("round outside training horizon")
    return spec.learning.rate * (1 + math.cos(math.pi * index / spec.learning.rounds)) / 2


@dataclass(frozen=True)
class LocalRelease:
    delta: State
    quality: float
    monitor: float
    clipping: float


class LocalTraining:
    def __init__(
        self,
        root: Path,
        vocabulary: ClinicalLexicon,
        spec: Protocol,
        device: torch.device,
        teacher: RetinaTeacher | None,
    ) -> None:
        self.root = root
        self.vocabulary = vocabulary
        self.spec = spec
        self.device = device
        self.teacher = teacher

    def frames(
        self, rows: Sequence[Photograph], stream: torch.Generator, augment: bool
    ) -> RetinalFrames:
        return RetinalFrames(
            self.root,
            rows,
            self.vocabulary,
            self.spec.imaging,
            self.spec.network.sequence_limit,
            stream,
            augment,
        )

    def losses(self, model: TeleROP, data: RetinalFrames, indices: Sequence[int]) -> Iterator[Tensor]:
        for i in indices:
            batch = collate([data[i]]).to(self.device)
            reading = model(batch)
            signal = self.teacher(batch) if self.teacher is not None else None
            yield objective(reading, batch, self.spec.learning, signal).total[0]

    def validate(
        self, model: TeleROP, frames: RetinalFrames, center: Center, draws: RandomDraws
    ) -> tuple[float, float]:
        grades = read_grades(model, frames, self.spec.learning.batch_size, self.device)
        y = [row.observation.target for row in grades]
        s = [row.observation.score for row in grades]
        quality = 1.0
        if center.plan.weighted:
            correct = sum((score >= 0.5) == bool(t) for score, t in zip(s, y))
            quality = private_quality(correct, len(y), center.noise.quality, draws)
        auc = Curve.from_scores(y, s).auroc
        monitor = (0.5 if auc is None else auc) + draws.scalar(center.noise.quality * len(y))
        return quality, monitor

    def run(
        self, model: TeleROP, base: State, site: Center, state: RoundState, draws: RandomDraws
    ) -> LocalRelease:
        model.load_state_dict(base)
        model.train()
        learn = self.spec.learning
        stream = state.generators[site.site]
        train = self.frames(site.train, stream, True)
        valid = self.frames(site.validation, stream, False)
        parameters = tuple(model.parameters())
        clipping = state.clipping[site.site]
        if site.plan.adaptive:
            losses = self.losses(model, train, range(len(train)))
            clipping = norm_summary(
                losses, parameters, len(train), self.spec.privacy.bound, site.noise.summary, draws
            )
        optimizer = torch.optim.AdamW(
            parameters,
            lr=learning_rate(self.spec, state.round),
            weight_decay=learn.decay,
            betas=learn.betas,
            eps=learn.adam_epsilon,
        )
        for _ in range(site.plan.steps):
            chosen = draws.members(len(train), site.plan.rate)
            private_update(
                parameters,
                optimizer,
                self.losses(model, train, chosen),
                clipping,
                site.noise.gradient,
                site.plan.rate * len(train),
                draws,
            )
        quality, monitor = self.validate(model, valid, site, draws)
        return LocalRelease(difference(snapshot(model), base), quality, monitor, clipping)


def initial_state(model: TeleROP, sites: Sequence[str], spec: Protocol) -> RoundState:
    generators = {
        site: torch.Generator().manual_seed(spec.learning.seed + i)
        for i, site in enumerate(sorted(sites))
    }
    return RoundState(
        Server.start(model),
        0,
        {site: Composition() for site in sites},
        {site: spec.privacy.bound for site in sites},
        generators,
        Monitor(),
        None,
    )


def check_round(state: RoundState, sites: Sequence[Center], spec: Protocol) -> None:
    if state.round >= spec.learning.rounds:
        raise ValueError("communication horizon exhausted")
    for center in sites:
        events = center.noise.events(center.plan)
        bound = state.ledgers[center.site].prospective(events, spec.privacy.delta)
        if bound.epsilon > spec.privacy.epsilon + 1e-10:
            raise ValueError("proposed round exceeds site privacy budget")


def commit_round(
    state: RoundState,
    sites: Sequence[Center],
    clipped: Sequence[float],
    monitors: Sequence[float],
    mean: State,
    spec: Protocol,
) -> None:
    updated = state.server.advance(mean, spec.learning.momentum, spec.learning.server_rate)
    for center, bound in zip(sites, clipped):
        for event in center.noise.events(center.plan):
            state.ledgers[center.site].record(event)
        state.clipping[center.site] = bound
    state.server = updated
    state.round += 1
    state.monitor.update(sum(monitors) / len(monitors), state.round)
    if state.monitor.best_round == state.round:
        state.best_value = {key: value.clone() for key, value in updated.value.items()}


def federation_round(
    model: TeleROP, sites: Sequence[Center], worker: LocalTraining, state: RoundState, draws: RandomDraws
) -> None:
    spec = worker.spec
    check_round(state, sites, spec)
    results = [worker.run(model, state.server.value, center, state, draws) for center in sites]
    weights = masses([len(site.train) for site in sites], [result.quality for result in results])
    updates = [result.delta for result in results]
    if spec.privacy.shares:
        mean = shared_mean(updates, weights, spec.privacy.quantization)
    else:
        mean = direct_mean(updates, weights)
    commit_round(state, sites, [r.clipping for r in results], [r.monitor for r in results], mean, spec)
    model.load_state_dict(state.server.value)

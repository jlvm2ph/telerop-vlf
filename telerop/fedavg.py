from __future__ import annotations

from typing import Sequence

import torch

from .aggregation import difference, direct_mean, snapshot
from .assessment import read_grades
from .cohort import INTERNAL, Photograph
from .diagnostics import Curve
from .objective import objective
from .photometry import collate
from .rounds import LocalTraining, learning_rate
from .screen import TeleROP
from .storage import RoundState


def conventional_round(
    model: TeleROP, rows: Sequence[Photograph], worker: LocalTraining, state: RoundState
) -> None:
    spec = worker.spec
    sites = sorted({r.site for r in rows if r.site in INTERNAL})
    updates = []
    sizes = []
    scores = []
    for site in sites:
        generator = state.generators[site]
        local = worker.frames(
            [r for r in rows if r.site == site and r.split == "train"], generator, True
        )
        valid = worker.frames(
            [r for r in rows if r.site == site and r.split == "validation"], generator, False
        )
        if not len(local) or not len(valid):
            raise ValueError("FedAvg requires train and validation partitions")
        model.load_state_dict(state.server.value)
        model.train()
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=learning_rate(spec, state.round),
            betas=spec.learning.betas,
            weight_decay=spec.learning.decay,
            eps=spec.learning.adam_epsilon,
        )
        for _ in range(spec.learning.local_epochs):
            permutation = torch.randperm(len(local), generator=generator).tolist()
            for offset in range(0, len(local), spec.learning.batch_size):
                indexes = permutation[offset : offset + spec.learning.batch_size]
                batch = collate([local[i] for i in indexes]).to(worker.device)
                teacher = worker.teacher(batch) if worker.teacher else None
                optimizer.zero_grad(set_to_none=True)
                loss = objective(model(batch), batch, spec.learning, teacher)
                torch.autograd.backward(loss.total.mean())
                optimizer.step()
        predictions = read_grades(model, valid, spec.learning.batch_size, worker.device)
        curve = Curve.from_scores(
            [r.observation.target for r in predictions], [r.observation.score for r in predictions]
        )
        if curve.auroc is not None:
            scores.append(curve.auroc)
        sizes.append(len(local))
        updates.append(difference(snapshot(model), state.server.value))
    if not scores:
        raise ValueError("validation AUROC undefined at every center")
    mean = direct_mean(updates, [n / sum(sizes) for n in sizes])
    state.server = state.server.advance(mean, 0.0, 1.0)
    state.round += 1
    state.monitor.update(sum(scores) / len(scores), state.round)
    if state.monitor.best_round == state.round:
        state.best_value = {k: v.clone() for k, v in state.server.value.items()}
    model.load_state_dict(state.server.value)

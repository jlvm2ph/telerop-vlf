from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from .compression import StageSelection, apply_structure
from .screen import TeleROP
from .settings import Protocol
from .storage import load_tensors


@dataclass(frozen=True)
class Contrast:
    name: str
    changes: tuple[str, ...]
    initialization: str
    limitation: str


CONTRASTS = (
    Contrast("full", (), "adapted", "Exact retinal encoder initialization is unavailable."),
    Contrast(
        "without-distillation",
        ("learning.distillation=0",),
        "adapted",
        "Teacher evaluation is disabled.",
    ),
    Contrast(
        "without-pruning", (), "unpruned", "Requires the unpruned student topology and its weights."
    ),
    Contrast(
        "without-adaptive-privacy", ("privacy.adaptive=false",), "adapted", "Constant gradient clipping."
    ),
    Contrast(
        "without-secure-sum",
        ("privacy.shares=false",),
        "adapted",
        "Weighted updates are added directly.",
    ),
    Contrast(
        "without-vessel-geometry",
        ("network.geometry=false",),
        "adapted",
        "Requires compatible ablation weights.",
    ),
    Contrast(
        "without-factorization",
        ("network.factorized=false",),
        "adapted",
        "Requires compatible ablation weights.",
    ),
    Contrast("random-initialization", (), "random", "Retinal pretraining is omitted."),
    Contrast(
        "standard-fedavg", (), "adapted", "Conventional local optimization and sample-count aggregation."
    ),
    Contrast(
        "fixed-noise",
        ("privacy.calibration=false", "privacy.adaptive=false"),
        "adapted",
        "A fixed schedule is rejected when its accounting exceeds the budget.",
    ),
)


def contrast(name: str) -> Contrast:
    for choice in CONTRASTS:
        if choice.name == name:
            return choice
    raise ValueError("unknown Table VI comparison")


def read_structure(raw: list[dict[str, Any]]) -> list[StageSelection]:
    return [StageSelection(tuple(row["heads"]), tuple(row["hidden"])) for row in raw]


def start_model(spec: Protocol, weights: Path | None, choice: Contrast, device: torch.device) -> TeleROP:
    network = TeleROP(spec.network)
    if choice.initialization == "random":
        if weights is not None:
            raise ValueError("random initialization cannot accept trained weights")
    else:
        if weights is None:
            raise ValueError("this protocol requires an adapted student weight bundle")
        bundle = load_tensors(weights)
        if bundle["initialization"] != choice.initialization:
            raise ValueError("initialization provenance differs from the selected contrast")
        if bundle.get("structure"):
            if choice.initialization == "unpruned":
                raise ValueError("unpruned contrast cannot use a narrowed architecture")
            apply_structure(network, read_structure(bundle["structure"]))
        network.load_state_dict(bundle["weights"], strict=True)
    return network.to(device)

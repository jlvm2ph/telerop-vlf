from __future__ import annotations

import hashlib
import json
import os
import random
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from .accountant import Composition
from .aggregation import Server, State, same_shape
from .settings import Protocol


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


def digest_file(path: Path) -> str:
    state = hashlib.sha256()
    with path.open("rb") as stream:
        for buffer in iter(lambda: stream.read(1 << 20), b""):
            state.update(buffer)
    return state.hexdigest()


def protocol_stamp(config: Protocol, files: Mapping[str, Path]) -> str:
    material = {"configuration": asdict(config), "inputs": {k: digest_file(v) for k, v in files.items()}}
    return hashlib.sha256(json.dumps(material, sort_keys=True).encode()).hexdigest()


def save_atomic(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load_tensors(path: Path) -> Any:
    return torch.load(path, map_location="cpu", weights_only=True)


@dataclass
class Monitor:
    best: float | None = None
    best_round: int = 0
    stale: int = 0

    def update(self, score: float, round_number: int) -> None:
        if not np.isfinite(score):
            raise ValueError("nonfinite monitoring score")
        if self.best is None or score > self.best:
            self.best = score
            self.best_round = round_number
            self.stale = 0
        else:
            self.stale += 1


@dataclass
class RoundState:
    server: Server
    round: int
    ledgers: dict[str, Composition]
    clipping: dict[str, float]
    generators: dict[str, torch.Generator]
    monitor: Monitor
    best_value: State | None
    discarded: list[int] = field(default_factory=list)

    def persist(self, path: Path, stamp: str, seed: int) -> None:
        save_atomic(
            path,
            {
                "schema": 1,
                "signature": stamp,
                "seed": seed,
                "round": self.round,
                "server": self.server.value,
                "velocity": self.server.velocity,
                "ledgers": {k: v.dump() for k, v in self.ledgers.items()},
                "clipping": self.clipping,
                "augmentation": {k: v.get_state() for k, v in self.generators.items()},
                "torch_state": torch.random.get_rng_state(),
                "monitor": asdict(self.monitor),
                "best_value": self.best_value,
                "discarded": self.discarded,
            },
        )

    @classmethod
    def recover(
        cls, path: Path, stamp: str, seed: int, reference: Server, sites: Sequence[str]
    ) -> RoundState:
        obj = load_tensors(path)
        if obj.get("schema") != 1 or obj["signature"] != stamp or obj["seed"] != seed:
            raise ValueError("run and saved state have different inputs or settings")
        for key in ("server", "velocity"):
            same_shape(reference.value, obj[key])
        for key in ("ledgers", "clipping", "augmentation"):
            if set(obj[key]) != set(sites):
                raise ValueError("site roster changed during training")
        if obj["best_value"] is not None:
            same_shape(reference.value, obj["best_value"])
        set_seed(seed)
        torch.random.set_rng_state(obj["torch_state"])
        generators = {}
        for site, value in obj["augmentation"].items():
            generator = torch.Generator()
            generator.set_state(value)
            generators[site] = generator
        return cls(
            Server(obj["server"], obj["velocity"]),
            obj["round"],
            {k: Composition.restore(v) for k, v in obj["ledgers"].items()},
            obj["clipping"],
            generators,
            Monitor(**obj["monitor"]),
            obj["best_value"],
            obj.get("discarded", []),
        )

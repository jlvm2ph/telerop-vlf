from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, TypeVar

from omegaconf import OmegaConf


def finite(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def positive(value: float, name: str) -> None:
    if finite(value, name) <= 0:
        raise ValueError(f"{name} must be positive")


def fraction(value: float, name: str) -> None:
    if not 0 <= finite(value, name) <= 1:
        raise ValueError(f"{name} must be in the unit interval")


@dataclass(frozen=True)
class Imaging:
    size: int
    flip: float
    rotation: float
    jitter: float

    def __post_init__(self) -> None:
        if self.size < 16:
            raise ValueError("retinal image must support four resolutions")
        fraction(self.flip, "horizontal flip probability")
        fraction(self.jitter, "photometric jitter")
        if not 0 <= self.rotation <= 180:
            raise ValueError("rotation limit exceeds a half turn")


@dataclass(frozen=True)
class Network:
    widths: tuple[int, ...]
    depths: tuple[int, ...]
    encoder_heads: int
    head_width: int
    embedding: int
    fusion_layers: int
    decoder_layers: int
    decoder_ffn: int
    vocabulary: int
    language_heads: int
    projection_width: int
    expansion: int
    vessel_width: int
    sequence_limit: int
    factorized: bool
    geometry: bool

    def __post_init__(self) -> None:
        if len(self.widths) != 4 or len(self.depths) != 4:
            raise ValueError("the retinal encoder requires four stages")
        for name, value in asdict(self).items():
            if isinstance(value, int) and not isinstance(value, bool):
                positive(value, name)
        for width, depth in zip(self.widths, self.depths):
            positive(width, "stage channels")
            positive(depth, "stage blocks")
        if self.embedding % self.language_heads:
            raise ValueError("language attention must partition the embedding")
        if self.sequence_limit < 2 or self.vocabulary < 5:
            raise ValueError("word sequence cannot represent the control tokens")


@dataclass(frozen=True)
class Learning:
    rounds: int
    local_epochs: int
    batch_size: int
    rate: float
    decay: float
    betas: tuple[float, float]
    adam_epsilon: float
    patience: int
    momentum: float
    server_rate: float
    temperature: float
    distillation: float
    soft_targets: float
    features: float
    maps: float
    dice: float
    seed: int

    def __post_init__(self) -> None:
        for name in (
            "rounds",
            "local_epochs",
            "batch_size",
            "patience",
            "rate",
            "temperature",
            "adam_epsilon",
            "server_rate",
        ):
            positive(getattr(self, name), name)
        if len(self.betas) != 2:
            raise ValueError("Adam needs two coefficients")
        for value in (*self.betas, self.momentum):
            if not 0 <= value < 1:
                raise ValueError("moving average coefficient outside [0,1)")
        for name in ("decay", "distillation", "soft_targets", "features", "maps", "dice"):
            value = finite(getattr(self, name), name)
            if value < 0:
                raise ValueError(f"{name} must be nonnegative")


@dataclass(frozen=True)
class Privacy:
    bound: float
    noise: float
    delta: float
    epsilon: float
    quality_epsilon: float
    quality_noise: float
    summary_noise: float
    adaptive: bool
    shares: bool
    quantization: int
    calibration: bool
    weighted: bool

    def __post_init__(self) -> None:
        for name in (
            "bound",
            "noise",
            "epsilon",
            "quality_epsilon",
            "quality_noise",
            "summary_noise",
            "quantization",
        ):
            positive(getattr(self, name), name)
        if not 0 < self.delta < 1:
            raise ValueError("delta must be strictly between zero and one")
        if self.quality_epsilon >= self.epsilon:
            raise ValueError("quality allocation exhausts the total budget")


@dataclass(frozen=True)
class Protocol:
    imaging: Imaging
    network: Network
    learning: Learning
    privacy: Privacy


S = TypeVar("S", Imaging, Network, Learning, Privacy)


def section(kind: type[S], fields: dict[str, Any]) -> S:
    values: dict[str, Any] = {
        key: tuple(value) if isinstance(value, list) else value for key, value in fields.items()
    }
    return kind(**values)


def read_protocol(path: Path, overrides: tuple[str, ...] = ()) -> Protocol:
    base = OmegaConf.load(path)
    merged = OmegaConf.merge(base, OmegaConf.from_dotlist(list(overrides)))
    obj = OmegaConf.to_container(merged, resolve=True, throw_on_missing=True)
    if not isinstance(obj, dict) or set(obj) != {"imaging", "network", "learning", "privacy"}:
        raise ValueError("expected imaging, network, learning and privacy sections")
    return Protocol(
        section(Imaging, obj["imaging"]),
        section(Network, obj["network"]),
        section(Learning, obj["learning"]),
        section(Privacy, obj["privacy"]),
    )

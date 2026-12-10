from __future__ import annotations

import math
import secrets
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

import numpy as np
import torch
from torch import Tensor, nn

State = dict[str, Tensor]
PRIME = 2147483647


def snapshot(module: nn.Module) -> State:
    return {name: value.detach().cpu().clone() for name, value in module.named_parameters()}


def same_shape(left: Mapping[str, Tensor], right: Mapping[str, Tensor]) -> None:
    if left.keys() != right.keys():
        raise ValueError("model parameter names differ between round participants")
    for name in left:
        if left[name].shape != right[name].shape:
            raise ValueError("parameter shape changed within a round")


def difference(local: Mapping[str, Tensor], base: Mapping[str, Tensor]) -> State:
    same_shape(local, base)
    return {key: local[key] - value for key, value in base.items()}


def masses(sizes: Sequence[int], qualities: Sequence[float]) -> list[float]:
    if not sizes or len(sizes) != len(qualities):
        raise ValueError("missing site size or validation score")
    if any(n <= 0 for n in sizes) or any(not 0 <= q <= 1 for q in qualities):
        raise ValueError("invalid local weight")
    products = [n * q for n, q in zip(sizes, qualities)]
    weight = sum(products)
    if weight == 0:
        return [n / sum(sizes) for n in sizes]
    return [value / weight for value in products]


def direct_mean(updates: Sequence[State], weights: Sequence[float]) -> State:
    if len(updates) != len(weights) or not updates:
        raise ValueError("missing updates")
    total = {key: torch.zeros_like(value) for key, value in updates[0].items()}
    for update, weight in zip(updates, weights):
        same_shape(total, update)
        for key in total:
            total[key].add_(update[key], alpha=weight)
    return total


def residues(shape: torch.Size) -> Tensor:
    count = math.prod(shape)
    ceiling = (2**32 // PRIME) * PRIME
    out = np.empty(count, dtype=np.int64)
    offset = 0
    while offset < count:
        raw = np.frombuffer(secrets.token_bytes((count - offset) * 4), dtype="<u4")
        selected = raw[raw.astype(np.uint64) < ceiling]
        length = len(selected)
        out[offset : offset + length] = selected.astype(np.int64) % PRIME
        offset += length
    return torch.from_numpy(out).view(shape)


@dataclass(frozen=True)
class FixedPoint:
    scale: int
    parties: int

    def __post_init__(self) -> None:
        if self.parties < 2 or self.scale < 1:
            raise ValueError("secret sharing needs two participants and a positive scale")

    def encode(self, tensor: Tensor) -> Tensor:
        quantized = (tensor.detach().cpu().double() * self.scale).round()
        if not torch.isfinite(quantized).all():
            raise ValueError("nonfinite client update")
        if (quantized.abs() > (PRIME // 2) // self.parties).any():
            raise OverflowError("client update exceeds the signed aggregate range")
        return quantized.long().remainder(PRIME)

    def decode(self, value: Tensor, dtype: torch.dtype) -> Tensor:
        signed = torch.where(value > PRIME // 2, value - PRIME, value)
        return (signed.double() / self.scale).to(dtype)

    def split(self, encoded: Tensor) -> Iterable[Tensor]:
        remaining = encoded.clone()
        for _ in range(self.parties - 1):
            share = residues(encoded.shape)
            remaining = (remaining - share).remainder(PRIME)
            yield share
        yield remaining


def shared_mean(updates: Sequence[State], weights: Sequence[float], scale: int) -> State:
    if not updates or len(updates) != len(weights):
        raise ValueError("one weight required per site")
    field = FixedPoint(scale, len(updates))
    reference = updates[0]
    for update in updates:
        same_shape(update, reference)
    merged = {}
    for name, prototype in reference.items():
        holders = [torch.zeros_like(prototype, device="cpu", dtype=torch.int64) for _ in updates]
        for value, weight in zip(updates, weights):
            encoded = field.encode(value[name] * weight)
            for holder, share in zip(holders, field.split(encoded)):
                holder.add_(share).remainder_(PRIME)
        total = torch.zeros_like(holders[0])
        for holder in holders:
            total.add_(holder).remainder_(PRIME)
        merged[name] = field.decode(total, prototype.dtype)
    return merged


@dataclass
class Server:
    value: State
    velocity: State

    @classmethod
    def start(cls, module: nn.Module) -> Server:
        state = snapshot(module)
        return cls(state, {key: torch.zeros_like(value) for key, value in state.items()})

    def advance(self, mean: State, momentum: float, rate: float) -> Server:
        same_shape(self.value, mean)
        same_shape(self.value, self.velocity)
        if not 0 <= momentum < 1 or rate <= 0:
            raise ValueError("invalid server optimizer")
        velocity = {}
        value = {}
        for name, tensor in self.value.items():
            step = momentum * self.velocity[name] + (1 - momentum) * mean[name]
            updated = tensor + rate * step
            if not torch.isfinite(updated).all():
                raise FloatingPointError("invalid server update")
            velocity[name] = step
            value[name] = updated
        return Server(value, velocity)

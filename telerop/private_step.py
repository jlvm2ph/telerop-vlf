from __future__ import annotations

import math
import secrets
from typing import Iterable, Sequence

import numpy as np
import torch
from torch import Tensor, nn


class RandomDraws:
    def __init__(self, generator: np.random.Generator | None = None) -> None:
        self.generator = (
            generator if generator is not None else np.random.default_rng(secrets.randbits(256))
        )

    def members(self, size: int, rate: float) -> list[int]:
        if size <= 0 or not 0 < rate <= 1:
            raise ValueError("invalid Poisson population or probability")
        return np.flatnonzero(self.generator.random(size) < rate).tolist()

    def normal(self, like: Tensor) -> Tensor:
        values = self.generator.standard_normal(tuple(like.shape), dtype=np.float32)
        return torch.from_numpy(values).to(device=like.device, dtype=like.dtype)

    def scalar(self, deviation: float) -> float:
        return float(self.generator.normal(0.0, deviation))


def joint_norm(gradients: Sequence[Tensor | None]) -> Tensor:
    norms = [value.detach().float().norm(2) for value in gradients if value is not None]
    if not norms:
        raise ValueError("objective has no parameter gradients")
    norm = torch.stack(norms).norm(2)
    if not torch.isfinite(norm):
        raise FloatingPointError("nonfinite gradient")
    result_tensor: Tensor = norm
    return result_tensor


class ClippedSum:
    def __init__(self, parameters: Iterable[nn.Parameter], bound: float) -> None:
        self.parameters = tuple(p for p in parameters if p.requires_grad)
        if not self.parameters or bound <= 0 or not math.isfinite(bound):
            raise ValueError("invalid clipping configuration")
        self.bound = bound
        self.buffers = [torch.zeros_like(p) for p in self.parameters]

    def include(self, loss: Tensor) -> None:
        grads = torch.autograd.grad(loss, self.parameters, allow_unused=True)
        scale = (self.bound / joint_norm(grads).clamp_min(1e-30)).clamp(max=1.0)
        for buffer, grad in zip(self.buffers, grads):
            if grad is not None:
                buffer.add_(grad.detach() * scale)

    def install(self, expected: float, noise: float, draws: RandomDraws) -> None:
        if expected <= 0 or noise < 0:
            raise ValueError("invalid Gaussian update")
        for parameter, buffer in zip(self.parameters, self.buffers):
            perturbed = buffer + draws.normal(buffer) * (noise * self.bound)
            parameter.grad = perturbed / expected


def private_update(
    parameters: Sequence[nn.Parameter],
    optimizer: torch.optim.Optimizer,
    losses: Iterable[Tensor],
    bound: float,
    noise: float,
    expected: float,
    draws: RandomDraws,
) -> None:
    optimizer.zero_grad(set_to_none=True)
    clipped = ClippedSum(parameters, bound)
    for loss in losses:
        clipped.include(loss)
    clipped.install(expected, noise, draws)
    optimizer.step()


def norm_summary(
    losses: Iterable[Tensor],
    parameters: Sequence[nn.Parameter],
    public_size: int,
    bound: float,
    noise: float,
    draws: RandomDraws,
) -> float:
    if public_size <= 0 or bound <= 0 or noise <= 0:
        raise ValueError("invalid summary mechanism")
    mass = 0.0
    for loss in losses:
        grads = torch.autograd.grad(loss, parameters, allow_unused=True)
        mass += min(float(joint_norm(grads)) / bound, 1.0)
    released = (mass + draws.scalar(noise)) / public_size
    return bound * (0.5 + min(1.0, max(0.0, released)))


def private_quality(correct: int, size: int, deviation: float, draws: RandomDraws) -> float:
    if not 0 <= correct <= size or size < 1 or deviation <= 0:
        raise ValueError("invalid quality statistic")
    released = correct / size + draws.scalar(deviation)
    return min(1.0, max(0.0, released))

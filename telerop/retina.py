from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .settings import Network


class KernelHeads(nn.Module):
    def __init__(self, channels: int, heads: int, width: int) -> None:
        super().__init__()
        self.heads = heads
        self.width = width
        inner = heads * width
        self.query = nn.Linear(channels, inner, bias=False)
        self.key = nn.Linear(channels, inner, bias=False)
        self.value = nn.Linear(channels, inner, bias=False)
        self.output = nn.Linear(inner, channels, bias=False)

    def split(self, z: Tensor) -> Tensor:
        return z.reshape(z.shape[0], -1, self.heads, self.width).transpose(1, 2)

    def forward(self, tokens: Tensor) -> Tensor:
        q = F.elu(self.split(self.query(tokens)).float()) + 1
        k = F.elu(self.split(self.key(tokens)).float()) + 1
        v = self.split(self.value(tokens)).float()
        kv = k.transpose(-1, -2) @ v
        den = q @ k.sum(dim=-2, keepdim=True).transpose(-1, -2)
        result = (q @ kv) / den.clamp_min(1e-8)
        joined = result.transpose(1, 2).reshape(tokens.shape[0], tokens.shape[1], -1)
        result_tensor: Tensor = self.output(joined.to(tokens.dtype))
        return result_tensor


class RetinalStage(nn.Module):
    def __init__(self, inputs: int, channels: int, count: int, spec: Network) -> None:
        super().__init__()
        self.down = nn.Conv2d(inputs, channels, 3, stride=2, padding=1)
        self.spatial = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(channels, channels, 3, padding=1, groups=channels),
                    nn.Conv2d(channels, channels, 1),
                    nn.GroupNorm(1, channels),
                    nn.GELU(),
                )
                for _ in range(count)
            ]
        )
        self.kernel = KernelHeads(channels, spec.encoder_heads, spec.head_width)
        self.norm = nn.LayerNorm(channels)
        self.mixer = nn.Sequential(
            nn.LayerNorm(channels),
            nn.Linear(channels, channels * spec.expansion),
            nn.GELU(),
            nn.Linear(channels * spec.expansion, channels),
        )

    def forward(self, image: Tensor) -> Tensor:
        x = self.down(image)
        for layer in self.spatial:
            x = x + layer(x)
        batch, channels, height, width = x.shape
        tokens = x.flatten(2).transpose(1, 2)
        tokens = tokens + self.kernel(self.norm(tokens))
        tokens = tokens + self.mixer(tokens)
        result_tensor: Tensor = tokens.transpose(1, 2).reshape(batch, channels, height, width)
        return result_tensor


class RetinalEncoder(nn.Module):
    def __init__(self, spec: Network) -> None:
        super().__init__()
        self.stages = nn.ModuleList()
        inputs = 3
        for width, count in zip(spec.widths, spec.depths):
            self.stages.append(RetinalStage(inputs, width, count, spec))
            inputs = width
        self.project = nn.Linear(inputs, spec.embedding)

    def forward(self, image: Tensor) -> Tensor:
        for stage in self.stages:
            image = stage(image)
        result_tensor: Tensor = self.project(image.flatten(2).transpose(1, 2))
        return result_tensor


def vessel_block(inputs: int, channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(inputs, channels, 3, padding=1),
        nn.GroupNorm(1, channels),
        nn.SiLU(),
        nn.Conv2d(channels, channels, 3, padding=1),
        nn.GroupNorm(1, channels),
        nn.SiLU(),
    )


class VesselPyramid(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        levels = [width, width * 2, width * 4, width * 8]
        self.encoders = nn.ModuleList()
        channels = 3
        for size in levels:
            self.encoders.append(vessel_block(channels, size))
            channels = size
        self.decoders = nn.ModuleList()
        self.project = nn.ModuleList([nn.Conv2d(channels, width, 1)])
        for size in reversed(levels[:-1]):
            self.decoders.append(vessel_block(channels + size, size))
            self.project.append(nn.Conv2d(size, width, 1))
            channels = size
        self.weights = nn.Parameter(torch.zeros(len(levels)))
        self.mask = nn.Conv2d(width, 1, 1)

    def forward(self, image: Tensor) -> Tensor:
        skips = []
        value = image
        for i, encoder in enumerate(self.encoders):
            if i:
                value = F.max_pool2d(value, 2)
            value = encoder(value)
            skips.append(value)
        scales = [self.project[0](value)]
        for i, decoder in enumerate(self.decoders):
            skip = skips[-2 - i]
            raised = F.interpolate(value, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            value = decoder(torch.cat([raised, skip], dim=1))
            scales.append(self.project[i + 1](value))
        combined = torch.stack(
            [
                F.interpolate(scale, size=image.shape[-2:], mode="bilinear", align_corners=False)
                for scale in scales
            ]
        )
        weighted = combined * self.weights.softmax(0).view(-1, 1, 1, 1, 1)
        result_tensor: Tensor = self.mask(weighted.sum(dim=0))
        return result_tensor


def vascular_context(logits: Tensor, atlas: Tensor, confidence: Tensor) -> Tensor:
    probability = logits.sigmoid()
    density = probability.mean(dim=(-2, -1))
    gradients = (probability[..., 1:] - probability[..., :-1]).abs().mean(dim=(-2, -1)) + (
        probability[..., 1:, :] - probability[..., :-1, :]
    ).abs().mean(dim=(-2, -1))
    features = [density, gradients]
    for zone in (1, 2, 3):
        area = (atlas == zone).unsqueeze(1)
        total = area.sum(dim=(-2, -1))
        regional = (probability * area).sum(dim=(-2, -1)) / total.clamp_min(1)
        features.append(regional * confidence.unsqueeze(-1))
    return torch.cat(features, dim=-1)

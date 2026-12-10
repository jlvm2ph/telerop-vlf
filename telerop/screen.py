from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .language import Fusion, ReportDecoder
from .lexicon import PAD
from .photometry import Batch
from .retina import RetinalEncoder, VesselPyramid, vascular_context
from .settings import Network
from .vascular_tensor import profile_vector


@dataclass(frozen=True)
class Reading:
    stage: Tensor
    zone: Tensor
    plus: Tensor
    referral: Tensor
    words: Tensor
    visual: Tensor
    attention: Tensor
    vessel: Tensor | None


class TeleROP(nn.Module):
    def __init__(self, spec: Network) -> None:
        super().__init__()
        self.encoder = RetinalEncoder(spec)
        self.words = nn.Embedding(spec.vocabulary, spec.embedding, padding_idx=PAD)
        self.fusion = nn.ModuleList([Fusion(spec) for _ in range(spec.fusion_layers)])
        self.decoder = ReportDecoder(spec)
        self.vessel = VesselPyramid(spec.vessel_width) if spec.geometry else None
        inputs = spec.embedding + (23 if spec.geometry else 0)
        self.stage = nn.Linear(inputs, 6)
        self.zone = nn.Linear(inputs, 3)
        self.plus = nn.Linear(inputs, 3)
        self.referral = nn.Linear(inputs, 1)

    def forward(self, batch: Batch) -> Reading:
        visual = self.encoder(batch.image)
        language = self.words(batch.prompt)
        invalid = batch.prompt == PAD
        if invalid.all(dim=1).any():
            raise ValueError("empty language prompt")
        context = visual
        maps = []
        for block in self.fusion:
            context, weights = block(context, language, invalid)
            maps.append(weights)
        pooled = context.mean(dim=1)
        vessel = None
        if self.vessel is not None:
            vessel = self.vessel(batch.image)
            geom = vascular_context(vessel, batch.zones, batch.zone_weight)
            morphology = profile_vector(vessel.sigmoid(), batch.image, batch.zones, batch.zone_weight)
            pooled = torch.cat([pooled, geom, morphology], dim=-1)
        prefix = batch.report[:, :-1]
        words = self.decoder(self.words(prefix), context, prefix == PAD)
        return Reading(
            self.stage(pooled),
            self.zone(pooled),
            self.plus(pooled),
            self.referral(pooled).squeeze(-1),
            words,
            visual,
            torch.stack(maps, 1),
            vessel,
        )

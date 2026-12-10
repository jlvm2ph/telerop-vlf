from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from .settings import Network


class Fusion(nn.Module):
    def __init__(self, spec: Network) -> None:
        super().__init__()
        embedding = spec.embedding
        rank = spec.projection_width if spec.factorized else embedding
        self.spatial_q = nn.Linear(embedding, rank)
        self.spatial_k = nn.Linear(embedding, rank)
        self.channel_q = nn.Linear(embedding, rank) if spec.factorized else None
        self.channel_k = nn.Linear(embedding, rank) if spec.factorized else None
        self.value = nn.Linear(embedding, embedding)
        self.normalize = nn.LayerNorm(embedding)
        self.transform = nn.Sequential(
            nn.Linear(embedding, embedding * spec.expansion),
            nn.GELU(),
            nn.Linear(embedding * spec.expansion, embedding),
        )
        self.scale = math.sqrt(rank)

    def alignment(self, q: Tensor, k: Tensor, invalid: Tensor) -> Tensor:
        scores = q @ k.transpose(1, 2) / self.scale
        return scores.masked_fill(invalid[:, None, :], -torch.inf).softmax(-1)

    def forward(self, vision: Tensor, language: Tensor, invalid: Tensor) -> tuple[Tensor, Tensor]:
        spatial = self.alignment(self.spatial_q(vision), self.spatial_k(language), invalid)
        if self.channel_q is not None and self.channel_k is not None:
            channel = self.alignment(self.channel_q(vision), self.channel_k(language), invalid)
            weights = spatial * channel
        else:
            weights = spatial
        updated = self.normalize(vision + weights @ self.value(language))
        return updated + self.transform(updated), weights


class ReportDecoder(nn.Module):
    def __init__(self, spec: Network) -> None:
        super().__init__()
        self.position = nn.Embedding(spec.sequence_limit, spec.embedding)
        self.layers = nn.ModuleList(
            [
                nn.TransformerDecoderLayer(
                    spec.embedding,
                    spec.language_heads,
                    dim_feedforward=spec.decoder_ffn,
                    dropout=0.0,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(spec.decoder_layers)
            ]
        )
        self.norm = nn.LayerNorm(spec.embedding)
        self.output = nn.Linear(spec.embedding, spec.vocabulary)

    def forward(self, embedded: Tensor, memory: Tensor, padding: Tensor) -> Tensor:
        length = embedded.shape[1]
        indices = torch.arange(length, device=embedded.device)
        x = embedded + self.position(indices)[None]
        causal = indices[None, :] > indices[:, None]
        for layer in self.layers:
            x = layer(x, memory, tgt_mask=causal, tgt_key_padding_mask=padding)
        result_tensor: Tensor = self.output(self.norm(x))
        return result_tensor

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
import torch
from PIL import Image, ImageEnhance
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from .anatomy import Landmarks
from .cohort import Photograph, relative_file
from .lexicon import PAD, ClinicalLexicon
from .settings import Imaging


@dataclass(frozen=True)
class Exposure:
    mirror: bool = False
    degrees: float = 0.0
    brightness: float = 1.0
    contrast: float = 1.0

    @classmethod
    def draw(cls, spec: Imaging, generator: torch.Generator) -> Exposure:
        samples = torch.rand(4, generator=generator).tolist()
        return cls(
            samples[0] < spec.flip,
            (2 * samples[1] - 1) * spec.rotation,
            1 + (2 * samples[2] - 1) * spec.jitter,
            1 + (2 * samples[3] - 1) * spec.jitter,
        )

    def apply(self, value: Image.Image, size: int, categorical: bool) -> Image.Image:
        mode = Image.Resampling.NEAREST if categorical else Image.Resampling.BILINEAR
        result = value.resize((size, size), mode)
        if self.mirror:
            result = result.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if self.degrees:
            result = result.rotate(self.degrees, resample=mode)
        if not categorical:
            result = ImageEnhance.Brightness(result).enhance(self.brightness)
            result = ImageEnhance.Contrast(result).enhance(self.contrast)
        return result


@dataclass(frozen=True)
class Frame:
    image: Tensor
    mask: Tensor
    has_mask: bool
    zones: Tensor
    zone_weight: float
    prompt: Tensor
    report: Tensor
    has_report: bool
    stage: int
    zone: int
    plus: int
    referral: int


@dataclass(frozen=True)
class Batch:
    image: Tensor
    mask: Tensor
    has_mask: Tensor
    zones: Tensor
    zone_weight: Tensor
    prompt: Tensor
    report: Tensor
    has_report: Tensor
    stage: Tensor
    zone: Tensor
    plus: Tensor
    referral: Tensor

    def tensors(self) -> tuple[Tensor, ...]:
        return (
            self.image,
            self.mask,
            self.has_mask,
            self.zones,
            self.zone_weight,
            self.prompt,
            self.report,
            self.has_report,
            self.stage,
            self.zone,
            self.plus,
            self.referral,
        )

    def to(self, device: torch.device) -> Batch:
        return Batch(*(field.to(device) for field in self.tensors()))

    def one(self, index: int) -> Batch:
        if not 0 <= index < self.image.shape[0]:
            raise IndexError(index)
        return Batch(*(field[index : index + 1] for field in self.tensors()))


def collate(frames: Sequence[Frame]) -> Batch:
    if not frames:
        raise ValueError("cannot collate empty photograph selection")
    return Batch(
        torch.stack([f.image for f in frames]),
        torch.stack([f.mask for f in frames]),
        torch.tensor([f.has_mask for f in frames]),
        torch.stack([f.zones for f in frames]),
        torch.tensor([f.zone_weight for f in frames]),
        pad_sequence([f.prompt for f in frames], batch_first=True, padding_value=PAD),
        pad_sequence([f.report for f in frames], batch_first=True, padding_value=PAD),
        torch.tensor([f.has_report for f in frames]),
        torch.tensor([f.stage for f in frames]),
        torch.tensor([f.zone for f in frames]),
        torch.tensor([f.plus for f in frames]),
        torch.tensor([f.referral for f in frames], dtype=torch.float32),
    )


class RetinalFrames(Dataset[Frame]):
    def __init__(
        self,
        root: Path,
        rows: Sequence[Photograph],
        lexicon: ClinicalLexicon,
        imaging: Imaging,
        limit: int,
        generator: torch.Generator,
        augment: bool,
    ) -> None:
        if augment and any(row.split != "train" for row in rows):
            raise ValueError("augmentation is restricted to training")
        self.root = root
        self.rows = tuple(rows)
        self.lexicon = lexicon
        self.imaging = imaging
        self.limit = limit
        self.generator = generator
        self.augment = augment

    def __len__(self) -> int:
        return len(self.rows)

    def __iter__(self) -> Iterator[Frame]:
        for i in range(len(self)):
            yield self[i]

    def __getitem__(self, index: int) -> Frame:
        row = self.rows[index]
        size = self.imaging.size
        exposure = Exposure.draw(self.imaging, self.generator) if self.augment else Exposure()
        with Image.open(relative_file(self.root, row.image)) as source:
            original = source.size
            image = exposure.apply(source.convert("RGB"), size, False)
        pixels = torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).float() / 255
        mask = torch.zeros(1, size, size)
        if row.mask:
            with Image.open(relative_file(self.root, row.mask)) as source:
                if source.size != original:
                    raise ValueError("mask and image dimensions differ")
                resized = exposure.apply(source.convert("L"), size, True)
            mask = torch.from_numpy(np.asarray(resized).copy()).ne(0).float().unsqueeze(0)
        regions = torch.zeros(size, size, dtype=torch.long)
        weight = 0.0
        if row.landmarks:
            landmarks = Landmarks.read(relative_file(self.root, row.landmarks))
            atlas = landmarks.zones(original[1], original[0]).astype(np.uint8)
            warped = exposure.apply(Image.fromarray(atlas), size, True)
            regions = torch.from_numpy(np.asarray(warped).copy()).long()
            weight = landmarks.zone_weight
        prompt = self.lexicon.encode(row.prompt, self.limit)
        report = self.lexicon.encode(row.report, self.limit)
        return Frame(
            pixels,
            mask,
            bool(row.mask),
            regions,
            weight,
            torch.tensor(prompt.ids),
            torch.tensor(report.ids),
            bool(row.report.strip()),
            row.stage,
            row.zone - 1,
            row.plus,
            row.referral,
        )

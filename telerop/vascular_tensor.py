from __future__ import annotations

import numpy as np
import torch
from torch import Tensor

from .centerlines import measure_branches, zone_profiles
from .vascular_types import classify_branches


def profile_vector(probability: Tensor, image: Tensor, zones: Tensor, confidence: Tensor) -> Tensor:
    result = []
    for mask, photograph, atlas, weight in zip(probability.detach(), image.detach(), zones, confidence):
        binary = mask[0].cpu().numpy() >= 0.5
        regions = atlas.detach().cpu().numpy().astype(np.int64)
        if not np.any(regions):
            result.append(image.new_zeros(18))
            continue
        measured = measure_branches(binary, regions)
        color = photograph.permute(1, 2, 0).cpu().numpy().astype(np.float64)
        branches = classify_branches(measured, color)
        profiles = zone_profiles(binary, regions, branches)
        values = []
        for zone in profiles:
            for item, scale in (
                (zone.tortuosity, 1),
                (zone.avr, 1),
                (zone.maximum_width, max(binary.shape)),
            ):
                values.append(float(item) / scale if item is not None else 0.0)
                values.append(float(item is not None))
        result.append(torch.tensor(values, device=image.device, dtype=image.dtype) * weight)
    return torch.stack(result)

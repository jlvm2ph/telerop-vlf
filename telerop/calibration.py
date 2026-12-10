from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from .attribution import ablate_zones, grad_cam, image_curves, integrated_image
from .campaign import StudyInputs, evaluation_frames
from .cohort import read_manifest
from .experiments import contrast, start_model
from .lexicon import ClinicalLexicon
from .photometry import RetinalFrames, collate
from .pruning_path import narrow_iteratively
from .storage import load_tensors, save_atomic, set_seed


def prune(
    inputs: StudyInputs, output: Path, threshold: float | Sequence[float], device: torch.device
) -> dict[str, Any]:
    if output.exists() or inputs.initial is None:
        raise ValueError("pruning needs source weights and a new output")
    if inputs.contrast != "without-pruning":
        raise ValueError("use the unpruned architecture for structural selection")
    config = inputs.settings()
    set_seed(config.learning.seed)
    model = start_model(config, inputs.initial, contrast(inputs.contrast), device)
    lexicon = ClinicalLexicon.load(inputs.vocabulary, config.network.vocabulary)
    rows = [r for r in read_manifest(inputs.manifest) if r.split == "validation"]
    if not rows:
        raise ValueError("threshold calibration requires validation photographs")
    frames = RetinalFrames(
        inputs.manifest.parent,
        rows,
        lexicon,
        config.imaging,
        config.network.sequence_limit,
        torch.Generator(),
        False,
    )
    cutoffs = [threshold] if isinstance(threshold, (float, int)) else threshold
    selection, passes = narrow_iteratively(model, frames, cutoffs, device)
    save_atomic(
        output,
        {
            "initialization": "adapted",
            "structure": [asdict(s) for s in selection],
            "weights": model.cpu().state_dict(),
        },
    )
    return {
        "passes": [asdict(stage) for stage in passes],
        "parameters_before": passes[0].parameters_before,
        "parameters_after": passes[-1].parameters_after,
        "validation_accuracy": passes[-1].accuracy,
        "validation_auroc": passes[-1].auroc,
    }


def spatial_evaluation(
    inputs: StudyInputs,
    trained: Path,
    partition: str,
    method: str,
    steps: int,
    device: torch.device,
    external_manifest: Path | None = None,
) -> dict[str, Any]:
    if steps < 1:
        raise ValueError("invalid explanation evaluation protocol")
    config = inputs.settings()
    model = start_model(config, inputs.initial, contrast(inputs.contrast), device)
    bundle = load_tensors(trained)
    if bundle["signature"] != inputs.signature(config):
        raise ValueError("different training configuration")
    model.load_state_dict(bundle["best_value"])
    frames = evaluation_frames(inputs, config, partition, external_manifest)
    insertion = []
    deletion = []
    scores = []
    changes = []
    for frame in frames:
        batch = collate([frame]).to(device)
        baseline = torch.zeros_like(batch.image)
        if method == "grad-cam":
            attribution = grad_cam(model, batch)
        elif method == "integrated":
            attribution = integrated_image(model, batch, baseline, steps)
        else:
            raise ValueError("unknown spatial attribution rule")
        curves = image_curves(model, batch, attribution, baseline, steps)
        insertion.append(curves.insertion_auc)
        deletion.append(curves.deletion_auc)
        for record in ablate_zones(model, batch, attribution, baseline):
            scores.append(record.relevance)
            changes.append(record.score_change)
    from .agreement import faithfulness

    return {
        "images": len(frames),
        "insertion_auc": float(np.mean(insertion)),
        "deletion_auc": float(np.mean(deletion)),
        "zone_faithfulness": faithfulness(scores, changes),
    }

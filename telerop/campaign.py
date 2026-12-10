from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import torch

from .aggregation import Server
from .assessment import assessment_table, read_grades
from .cohort import EXTERNAL, INTERNAL, read_manifest, relative_file
from .collectives import distributed_round
from .experiments import contrast, start_model
from .fedavg import conventional_round
from .lexicon import ClinicalLexicon
from .objective import RetinaTeacher
from .photometry import RetinalFrames
from .private_step import RandomDraws
from .round_guard import exclusive_run, finish_reservation, reconcile, reserve, synchronize, writer
from .rounds import LocalTraining, centers, federation_round, initial_state
from .settings import Protocol, read_protocol
from .storage import RoundState, load_tensors, protocol_stamp, set_seed


@dataclasses.dataclass(frozen=True)
class StudyInputs:
    manifest: Path
    vocabulary: Path
    protocol: Path
    initial: Path | None
    teacher: Path | None
    contrast: str
    overrides: tuple[str, ...]

    def signature(self, config: Protocol) -> str:
        files = {"cohort": self.manifest, "vocabulary": self.vocabulary}
        if self.initial:
            files["initial"] = self.initial
        if self.teacher:
            files["teacher"] = self.teacher
        return self.contrast + "/" + protocol_stamp(config, files)

    def settings(self) -> Protocol:
        choice = contrast(self.contrast)
        return read_protocol(self.protocol, (*choice.changes, *self.overrides))


def train(
    inputs: StudyInputs, output: Path, device: torch.device, resume: bool, distributed: bool = False
) -> dict[str, Any]:
    with exclusive_run(output, distributed):
        return train_locked(inputs, output, device, resume, distributed)


def train_locked(
    inputs: StudyInputs, output: Path, device: torch.device, resume: bool, distributed: bool
) -> dict[str, Any]:
    config = inputs.settings()
    set_seed(config.learning.seed)
    if output.exists() != resume:
        raise ValueError("use a new output for training or select resume for an existing run")
    if config.learning.distillation and inputs.teacher is None:
        raise ValueError("an aligned retinal teacher is required by this loss")
    choice = contrast(inputs.contrast)
    model = start_model(config, inputs.initial, choice, device)
    rows = read_manifest(inputs.manifest)
    if any(not row.split for row in rows):
        raise ValueError("assign all internal patients to a partition before training")
    site_ids = sorted({r.site for r in rows if r.site in INTERNAL})
    lexicon = ClinicalLexicon.load(inputs.vocabulary, config.network.vocabulary)
    teacher = (
        RetinaTeacher(inputs.teacher, device)
        if config.learning.distillation and inputs.teacher
        else None
    )
    worker = LocalTraining(inputs.manifest.parent, lexicon, config, device, teacher)
    signature = inputs.signature(config)
    if resume:
        state = RoundState.recover(
            output, signature, config.learning.seed, Server.start(model), site_ids
        )
    else:
        state = initial_state(model, site_ids, config)
    standard = choice.name == "standard-fedavg"
    sites = [] if standard else list(centers(rows, config).values())
    if distributed and standard:
        raise ValueError("conventional FedAvg uses the single-process research runner")
    if not resume and writer(distributed):
        state.persist(output, signature, config.learning.seed)
    synchronize(distributed)
    if not standard:
        reconcile(output, signature, state, sites, config, distributed)
    draws = RandomDraws()
    while state.round < config.learning.rounds and state.monitor.stale < config.learning.patience:
        if not standard:
            reserve(output, signature, state, sites, config, distributed)
        if standard:
            conventional_round(model, rows, worker, state)
        elif distributed:
            distributed_round(model, sites, worker, state, draws)
        else:
            federation_round(model, sites, worker, state, draws)
        if writer(distributed):
            state.persist(output, signature, config.learning.seed)
        if not standard:
            finish_reservation(output, distributed)
    bounds = (
        {}
        if standard
        else {
            site: dataclasses.asdict(ledger.bound(config.privacy.delta))
            for site, ledger in state.ledgers.items()
        }
    )
    return {
        "rounds_completed": state.round - len(state.discarded),
        "reserved_rounds_discarded": state.discarded,
        "selected_round": state.monitor.best_round,
        "scope": "nonprivate FedAvg" if standard else "research accountant, photograph adjacency",
        "per_center_bounds": bounds,
        "planned_noise": {s.site: dataclasses.asdict(s.noise) for s in sites},
    }


def evaluation_frames(
    inputs: StudyInputs, config: Protocol, partition: str, external_manifest: Path | None
) -> RetinalFrames:
    if partition not in {"validation", "test", "external"}:
        raise ValueError("choose a held-out split")
    original = read_manifest(inputs.manifest)
    manifest = inputs.manifest
    if external_manifest is None:
        rows = [r for r in original if r.split == partition]
    else:
        if partition != "external":
            raise ValueError("an independent manifest is only valid for external evaluation")
        manifest = external_manifest
        rows = read_manifest(manifest)
        if any(r.site not in EXTERNAL or r.split != "external" for r in rows):
            raise ValueError("independent evaluation accepts only NICU-F and NICU-G")
        internal = [r for r in original if r.site in INTERNAL]
        subjects = {r.subject for r in internal}
        photos = {r.photo for r in internal}
        assets = {relative_file(inputs.manifest.parent, r.image) for r in internal}
        if any(
            r.subject in subjects
            or r.photo in photos
            or relative_file(manifest.parent, r.image) in assets
            for r in rows
        ):
            raise ValueError("external roster overlaps an internal subject or photograph")
    if not rows:
        raise ValueError("no held-out photographs in selected partition")
    lexicon = ClinicalLexicon.load(inputs.vocabulary, config.network.vocabulary)
    return RetinalFrames(
        manifest.parent,
        rows,
        lexicon,
        config.imaging,
        config.network.sequence_limit,
        torch.Generator(),
        False,
    )


def evaluate(
    inputs: StudyInputs,
    trained: Path,
    partition: str,
    device: torch.device,
    threshold: float,
    external_manifest: Path | None = None,
) -> dict[str, Any]:
    config = inputs.settings()
    set_seed(config.learning.seed)
    bundle = load_tensors(trained)
    if bundle["signature"] != inputs.signature(config):
        raise ValueError("evaluation state and research inputs have different signatures")
    model = start_model(config, inputs.initial, contrast(inputs.contrast), device)
    selected = bundle["best_value"]
    if selected is None:
        raise ValueError("no completed validation round")
    model.load_state_dict(selected)
    frames = evaluation_frames(inputs, config, partition, external_manifest)
    return assessment_table(read_grades(model, frames, config.learning.batch_size, device), threshold)

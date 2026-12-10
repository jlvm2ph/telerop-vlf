from __future__ import annotations

import argparse
import json
import logging
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.distributed as dist
from PIL import Image

from .budget_review import compare_schedules
from .calibration import prune, spatial_evaluation
from .campaign import StudyInputs, evaluate, train
from .cohort import partition_patients, read_manifest, write_manifest
from .comparisons import benchmarking, read_scores
from .design_limits import design_report
from .enrollment import eligible, read_intake
from .experiments import CONTRASTS
from .landmarking import locate
from .measurements import summarize_measurements
from .native_fundus import prepare_public_index
from .operations import cohort_report, convergence_report, geometry_report, reader_report, term_report
from .provenance import verify_release
from .settings import read_protocol
from .teacher_cohort import teacher_inventory
from .vocabulary_review import assemble


def study_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("manifest", type=Path)
    parser.add_argument("vocabulary", type=Path)
    parser.add_argument("--protocol", type=Path, default=Path("study/screening.yaml"))
    parser.add_argument("--initial", type=Path)
    parser.add_argument("--teacher", type=Path)
    parser.add_argument("--contrast", choices=[c.name for c in CONTRASTS], default="full")
    parser.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE")
    parser.add_argument("--device", default="cpu")


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="telerop")
    subs = root.add_subparsers(dest="command", required=True)
    train_p = subs.add_parser("train", help="optimize site models and aggregate rounds")
    study_arguments(train_p)
    train_p.add_argument("--output", type=Path, required=True)
    train_p.add_argument("--resume", action="store_true")
    train_p.add_argument("--distributed", action="store_true")
    evaluate_p = subs.add_parser("assess", help="score a held-out patient partition")
    study_arguments(evaluate_p)
    evaluate_p.add_argument("state", type=Path)
    evaluate_p.add_argument("--split", choices=["test", "external", "validation"], default="test")
    evaluate_p.add_argument("--external-manifest", type=Path)
    evaluate_p.add_argument("--threshold", type=float, default=0.5)
    spatial = subs.add_parser(
        "spatial-assessment", help="measure insertion, deletion and regional masking"
    )
    study_arguments(spatial)
    spatial.add_argument("state", type=Path)
    spatial.add_argument("--method", choices=["integrated", "grad-cam"], required=True)
    spatial.add_argument("--split", choices=["test", "external", "validation"], default="test")
    spatial.add_argument("--external-manifest", type=Path)
    spatial.add_argument("--steps", type=int, default=16)
    narrow = subs.add_parser("prune", help="rank validation gradients and narrow heads and channels")
    study_arguments(narrow)
    narrow.add_argument("--threshold", type=float, nargs="+", required=True)
    narrow.add_argument("--output", type=Path, required=True)
    split = subs.add_parser("partition", help="assign complete subject histories within each center")
    split.add_argument("manifest", type=Path)
    split.add_argument("output", type=Path)
    split.add_argument("--seed", type=int, default=317)
    audit = subs.add_parser("cohort", help="inspect site composition and optional pixel duplicates")
    audit.add_argument("manifest", type=Path)
    audit.add_argument("--pixels", action="store_true")
    geometry = subs.add_parser("morphometry", help="measure annotated vessel masks in retinal zones")
    geometry.add_argument("mask", type=Path)
    geometry.add_argument("landmarks", type=Path)
    geometry.add_argument("--types", type=Path)
    locate_p = subs.add_parser(
        "localize", help="combine supplied landmark heatmaps with disc circle votes"
    )
    locate_p.add_argument("photo", type=Path)
    locate_p.add_argument("heatmaps", type=Path)
    locate_p.add_argument("--radii", nargs="+", type=int, required=True)
    terms = subs.add_parser("rank-terms", help="rank candidate terms in an authorized text corpus")
    terms.add_argument("reports", type=Path)
    terms.add_argument("--limit", type=int, default=2100)
    readers = subs.add_parser("readers", help="analyze clinician consensus and feature coverage")
    readers.add_argument("observations", type=Path)
    readers.add_argument("--tune-on-validation", action="store_true")
    convergence = subs.add_parser(
        "convergence", help="measure round-to-threshold from observed accuracies"
    )
    convergence.add_argument("observations", type=Path)
    inclusion = subs.add_parser("enrollment", help="apply birth and image-quality inclusion rules")
    inclusion.add_argument("manifest", type=Path)
    inclusion.add_argument("intake", type=Path)
    inclusion.add_argument("output", type=Path)
    compare = subs.add_parser("compare", help="compare paired referral predictions on the same patients")
    compare.add_argument("manifest", type=Path)
    compare.add_argument("scores", type=Path)
    compare.add_argument("reference")
    compare.add_argument("--split", choices=["validation", "test", "external"], default="test")
    compare.add_argument("--replicates", type=int, default=0)
    compare.add_argument("--seed", type=int, default=317)
    measured = subs.add_parser(
        "measurements", help="summarize supplied timing and privacy audit outcomes"
    )
    measured.add_argument("observations", type=Path)
    lex = subs.add_parser("assemble-lexicon", help="combine clinician-reviewed terms and general tokens")
    lex.add_argument("reports", type=Path)
    lex.add_argument("reviews", type=Path)
    lex.add_argument("general", type=Path)
    lex.add_argument("output", type=Path)
    lex.add_argument("--medical-quota", type=int, default=2100)
    lex.add_argument("--general-quota", type=int, default=400)
    native = subs.add_parser(
        "prepare-teacher-index",
        help="join native EyePACS labels and Messidor-2 examination pairs to extracted images",
    )
    native.add_argument("output", type=Path)
    native.add_argument("--eyepacs-train", type=Path)
    native.add_argument("--eyepacs-labels", type=Path)
    native.add_argument("--eyepacs-ungraded", type=Path)
    native.add_argument("--messidor-images", type=Path)
    native.add_argument("--messidor-pairs", type=Path)
    native.add_argument("--left-column", default="left")
    native.add_argument("--right-column", default="right")
    native.add_argument("--sheet")
    native.add_argument("--roster", type=Path)
    corpus = subs.add_parser("teacher-corpus", help="inventory the separate retinal adaptation corpus")
    corpus.add_argument("index", type=Path)
    corpus.add_argument("--pixels", action="store_true")
    release = subs.add_parser("integrity", help="verify the release inventory and source restrictions")
    release.add_argument("directory", type=Path, nargs="?", default=Path("."))
    budget = subs.add_parser(
        "privacy-plan", help="account for updates and auxiliary releases at each center"
    )
    budget.add_argument("manifest", type=Path)
    budget.add_argument("--protocol", type=Path, default=Path("study/screening.yaml"))
    design = subs.add_parser(
        "design-review", help="check measured validation candidates against design limits"
    )
    design.add_argument("observations", type=Path)
    return root


def run_study(args: argparse.Namespace) -> dict[str, Any]:
    inputs = StudyInputs(
        args.manifest,
        args.vocabulary,
        args.protocol,
        args.initial,
        args.teacher,
        args.contrast,
        tuple(args.set),
    )
    device = torch.device(args.device)
    if args.command == "assess":
        return evaluate(inputs, args.state, args.split, device, args.threshold, args.external_manifest)
    if args.command == "prune":
        return prune(inputs, args.output, args.threshold, device)
    if args.command == "spatial-assessment":
        return spatial_evaluation(
            inputs, args.state, args.split, args.method, args.steps, device, args.external_manifest
        )
    if not args.distributed:
        return train(inputs, args.output, device, args.resume)
    dist.init_process_group("gloo")
    try:
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
            torch.cuda.set_device(device)
        result = train(inputs, args.output, device, args.resume, True)
        return result if dist.get_rank() == 0 else {}
    finally:
        dist.destroy_process_group()


def other(args: argparse.Namespace) -> object:
    if args.command == "privacy-plan":
        return compare_schedules(read_manifest(args.manifest), read_protocol(args.protocol))
    if args.command == "design-review":
        return design_report(args.observations)
    if args.command == "integrity":
        return verify_release(args.directory)
    if args.command == "assemble-lexicon":
        return asdict(
            assemble(
                args.reports,
                args.reviews,
                args.general,
                args.output,
                args.medical_quota,
                args.general_quota,
            )
        )
    if args.command == "prepare-teacher-index":
        return prepare_public_index(
            args.output,
            args.eyepacs_train,
            args.eyepacs_labels,
            args.eyepacs_ungraded,
            args.messidor_images,
            args.messidor_pairs,
            args.left_column,
            args.right_column,
            args.sheet,
            args.roster,
        )
    if args.command == "teacher-corpus":
        return teacher_inventory(args.index, args.pixels)
    if args.command == "enrollment":
        if args.manifest.resolve().parent != args.output.resolve().parent:
            raise ValueError("eligible manifest must share the original asset root")
        kept, summary = eligible(read_manifest(args.manifest), read_intake(args.intake))
        write_manifest(args.output, kept)
        return asdict(summary)
    if args.command == "compare":
        return benchmarking(
            read_manifest(args.manifest),
            read_scores(args.scores),
            args.split,
            args.reference,
            args.replicates,
            args.seed,
        )
    if args.command == "measurements":
        return summarize_measurements(args.observations)
    if args.command == "partition":
        if args.manifest.resolve().parent != args.output.resolve().parent:
            raise ValueError("partitioned manifest must retain its relative asset root")
        rows = partition_patients(read_manifest(args.manifest), args.seed)
        write_manifest(args.output, rows)
        return cohort_report(args.output, False)
    if args.command == "cohort":
        return cohort_report(args.manifest, args.pixels)
    if args.command == "morphometry":
        return geometry_report(args.mask, args.landmarks, args.types)
    if args.command == "localize":
        with Image.open(args.photo) as source:
            image = np.asarray(source.convert("RGB"), dtype=float)
        with np.load(args.heatmaps, allow_pickle=False) as maps:
            nasal = maps["nasal_ora"] if "nasal_ora" in maps else None
            ora = None if nasal is None else (float(nasal[0]), float(nasal[1]))
            return asdict(
                locate(image, maps["disc"], maps["fovea"], float(maps["confidence"]), ora, args.radii)
            )
    if args.command == "rank-terms":
        return term_report(args.reports, args.limit)
    if args.command == "readers":
        return reader_report(args.observations, args.tune_on_validation)
    return convergence_report(args.observations)


def main(argv: Sequence[str] | None = None) -> None:
    args = parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.command in {"assess", "train", "prune", "spatial-assessment"}:
        result: object = run_study(args)
    else:
        result = other(args)
    if result:
        logging.info("%s", json.dumps(result, allow_nan=False, sort_keys=True))
        if isinstance(result, dict) and result.get("status") == "FAIL":
            raise SystemExit(1)


if __name__ == "__main__":
    main()

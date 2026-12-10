from __future__ import annotations

import csv
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from .lexicon import CONTROL, ClinicalLexicon, rank_terms, words


@dataclass(frozen=True)
class TermReview:
    term: str
    first: bool
    second: bool

    @property
    def accepted(self) -> bool:
        return self.first and self.second


def read_review(path: Path) -> list[TermReview]:
    entries = []
    seen: set[str] = set()
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if set(reader.fieldnames or []) != {"term", "reader_a", "reader_b"}:
            raise ValueError("clinical review needs two independent reader decisions")
        for row in reader:
            term = row["term"]
            if words(term) != [term] or term in seen:
                raise ValueError("each reviewed term must be a unique normalized lexeme")
            decisions = (row["reader_a"], row["reader_b"])
            if any(x not in {"accept", "reject"} for x in decisions):
                raise ValueError("unknown clinician review decision")
            entries.append(TermReview(term, decisions[0] == "accept", decisions[1] == "accept"))
            seen.add(term)
    return entries


def select_relevant(reports: Sequence[str], reviews: Sequence[TermReview], limit: int) -> list[str]:
    approved = {r.term for r in reviews if r.accepted}
    ranking = rank_terms(reports)
    tokens = [term for term, _ in ranking if term in approved]
    if len(tokens) < limit:
        raise ValueError("fewer reviewed in-corpus medical terms than requested")
    return tokens[:limit]


def symbol_inventory(path: Path) -> list[str]:
    symbols = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    if len(symbols) != len(set(symbols)):
        raise ValueError("general vocabulary contains duplicate entries")
    if any(any(c.isspace() for c in symbol) for symbol in symbols):
        raise ValueError("general symbols cannot contain internal whitespace")
    return symbols


def adjacent_counts(
    entries: Mapping[tuple[str, ...], int], allowed: set[str]
) -> Counter[tuple[str, str]]:
    counts: Counter[tuple[str, str]] = Counter()
    for sequence, total in entries.items():
        for left, right in zip(sequence, sequence[1:]):
            if left + right in allowed:
                counts[left, right] += total
    return counts


def apply_pair(sequence: tuple[str, ...], pair: tuple[str, str]) -> tuple[str, ...]:
    merged = []
    position = 0
    while position < len(sequence):
        left = sequence[position]
        if left == pair[0] and position + 1 < len(sequence) and sequence[position + 1] == pair[1]:
            merged.append(left + pair[1])
            position += 2
        else:
            merged.append(left)
            position += 1
    return tuple(merged)


def learn_fallback(reports: Sequence[str], allowed: set[str]) -> list[tuple[str, str]]:
    sequences: Counter[tuple[str, ...]] = Counter()
    for text in reports:
        sequences.update(tuple(term) for term in words(text) if len(term) > 1)
    pairs = []
    while sequences:
        counts = adjacent_counts(sequences, allowed)
        if not counts:
            break
        chosen = min(counts, key=lambda pair: (-counts[pair], pair))
        pairs.append(chosen)
        updated: Counter[tuple[str, ...]] = Counter()
        for sequence, count in sequences.items():
            updated[apply_pair(sequence, chosen)] += count
        sequences = updated
    return pairs


@dataclass(frozen=True)
class VocabularyCoverage:
    reports: int
    lexical_units: int
    unknown_pieces: int
    represented_pieces: int
    truncated_reports: int
    unknown_fraction: float | None


def coverage(lexicon: ClinicalLexicon, reports: Iterable[str], limit: int) -> VocabularyCoverage:
    documents = units = unknown = pieces = cut = 0
    for report in reports:
        encoding = lexicon.encode(report, limit)
        documents += 1
        units += len(words(report))
        unknown += encoding.unknowns
        pieces += len(encoding.ids) - 2
        cut += int(encoding.truncated)
    return VocabularyCoverage(
        documents, units, unknown, pieces - unknown, cut, unknown / pieces if pieces else None
    )


def build_reviewed(
    reports: Sequence[str],
    reviews: Sequence[TermReview],
    general: Sequence[str],
    medical_quota: int,
    general_quota: int,
) -> ClinicalLexicon:
    if medical_quota < 1 or general_quota < len(CONTROL):
        raise ValueError("quotas must accommodate domain and boundary terms")
    medical = select_relevant(reports, reviews, medical_quota)
    stop = set(CONTROL) | set(medical)
    common = [token for token in general if token not in stop]
    common_needed = general_quota - len(CONTROL)
    if len(common) < common_needed:
        raise ValueError("insufficient distinct general symbols")
    tokens = [*CONTROL, *medical, *common[:common_needed]]
    pairs = learn_fallback(reports, set(tokens))
    return ClinicalLexicon(tokens, pairs)


def assemble(
    reports: Path, reviews: Path, general: Path, output: Path, medical_quota: int, general_quota: int
) -> VocabularyCoverage:
    documents = [s for s in reports.read_text().splitlines() if s.strip()]
    vocabulary = build_reviewed(
        documents, read_review(reviews), symbol_inventory(general), medical_quota, general_quota
    )
    with output.open("x", encoding="utf-8") as sink:
        json.dump(
            {"tokens": vocabulary.tokens, "merges": list(vocabulary.ranks)},
            sink,
            ensure_ascii=False,
            indent=2,
        )
        sink.write("\n")
    return coverage(vocabulary, documents, 96)

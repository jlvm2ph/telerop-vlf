from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

CONTROL = ("<pad>", "<start>", "<end>", "<unk>")
PAD, START, END, UNKNOWN = range(4)
LEXEME = re.compile(r"[^\W_]+(?:[-'][^\W_]+)*|[^\w\s]", re.UNICODE)


def words(text: str) -> list[str]:
    return LEXEME.findall(text.casefold())


def rank_terms(documents: Iterable[str]) -> list[tuple[str, float]]:
    totals: Counter[str] = Counter()
    mass: dict[str, float] = {}
    count = 0
    for document in documents:
        counts = Counter(words(document))
        size = sum(counts.values())
        if not size:
            continue
        count += 1
        totals.update(counts.keys())
        for term, frequency in counts.items():
            mass[term] = mass.get(term, 0.0) + frequency / size
    scores = [
        (term, weight * (1 + math.log((count + 1) / (1 + totals[term]))))
        for term, weight in mass.items()
    ]
    return sorted(scores, key=lambda pair: (-pair[1], pair[0]))


@dataclass(frozen=True)
class Encoding:
    ids: tuple[int, ...]
    truncated: bool
    unknowns: int


class ClinicalLexicon:
    def __init__(self, tokens: Sequence[str], merges: Sequence[Sequence[str]]) -> None:
        if tuple(tokens[:4]) != CONTROL:
            raise ValueError("reserved tokens must start the vocabulary")
        if len(set(tokens)) != len(tokens) or any(not t for t in tokens):
            raise ValueError("duplicate or empty vocabulary item")
        self.tokens = tuple(tokens)
        self.ids = {value: i for i, value in enumerate(tokens)}
        self.ranks: dict[tuple[str, str], int] = {}
        for index, parts in enumerate(merges):
            if len(parts) != 2 or any(not p for p in parts):
                raise ValueError("merge rule requires two symbols")
            pair = (parts[0], parts[1])
            if pair in self.ranks:
                raise ValueError("duplicate merge rule")
            self.ranks[pair] = index

    @classmethod
    def load(cls, path: Path, size: int) -> ClinicalLexicon:
        with path.open(encoding="utf-8") as stream:
            obj = json.load(stream)
        vocabulary = cls(obj["tokens"], obj["merges"])
        if len(vocabulary.tokens) != size:
            raise ValueError("token count differs from the network vocabulary size")
        return vocabulary

    def subwords(self, term: str) -> list[str]:
        symbols = list(term)
        while len(symbols) > 1:
            pairs = list(zip(symbols, symbols[1:]))
            eligible = [pair for pair in pairs if pair in self.ranks]
            if not eligible:
                break
            chosen = min(eligible, key=self.ranks.__getitem__)
            result = []
            i = 0
            while i < len(symbols):
                if i < len(pairs) and pairs[i] == chosen:
                    result.append(chosen[0] + chosen[1])
                    i += 2
                else:
                    result.append(symbols[i])
                    i += 1
            symbols = result
        return symbols

    def encode(self, text: str, limit: int) -> Encoding:
        if limit < 2:
            raise ValueError("sequence needs room for boundaries")
        body: list[int] = []
        for term in words(text):
            if term in self.ids:
                body.append(self.ids[term])
            else:
                body.extend(self.ids.get(piece, UNKNOWN) for piece in self.subwords(term))
        selected = body[: limit - 2]
        return Encoding((START, *selected, END), len(selected) != len(body), selected.count(UNKNOWN))

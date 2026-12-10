from __future__ import annotations

import ast
import hashlib
import io
import json
import re
import tokenize
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator, Mapping, Sequence

from .storage import digest_file

INDEX = "integrity_manifest.json"


@dataclass(frozen=True)
class FileRecord:
    name: str
    size: int
    sha256: str


@dataclass(frozen=True)
class SourceSize:
    files: int
    logical_lines: int
    content_lines: int


@dataclass(frozen=True)
class Finding:
    file: str
    category: str
    line: int | None


def release_files(root: Path) -> Iterator[Path]:
    for asset in sorted(root.rglob("*")):
        relative = asset.relative_to(root)
        if any(
            piece in {"__pycache__", ".mypy_cache", ".ruff_cache", ".git"} for piece in relative.parts
        ):
            continue
        if asset.is_symlink():
            raise ValueError("release inventory cannot contain symbolic links")
        if asset.is_file():
            yield asset


def inventory(root: Path) -> list[FileRecord]:
    return [
        FileRecord(path.relative_to(root).as_posix(), path.stat().st_size, digest_file(path))
        for path in release_files(root)
        if path != root / INDEX
    ]


def compare_records(
    actual: Sequence[FileRecord], declared: Sequence[FileRecord]
) -> dict[str, list[str]]:
    by_name = {x.name: x for x in actual}
    prior = {x.name: x for x in declared}
    if len(prior) != len(declared):
        raise ValueError("duplicate file in the release inventory")
    extra = sorted(by_name.keys() - prior.keys())
    missing = sorted(prior.keys() - by_name.keys())
    changed = sorted(name for name in by_name.keys() & prior.keys() if by_name[name] != prior[name])
    return {"changed": changed, "missing": missing, "extra": extra}


def source_size(paths: Sequence[Path]) -> SourceSize:
    logical = 0
    physical = 0
    for path in paths:
        raw = path.read_bytes()
        tokens = list(tokenize.tokenize(io.BytesIO(raw).readline))
        physical += len(
            {t.start[0] for t in tokens if t.type in (tokenize.NAME, tokenize.NUMBER, tokenize.STRING)}
        )
        logical += sum(t.type == tokenize.NEWLINE for t in tokens)
    return SourceSize(len(paths), logical, physical)


def import_graph(source: Path) -> dict[str, set[str]]:
    graph = {}
    names = {p.stem for p in source.glob("*.py")}
    for file in source.glob("*.py"):
        edges = set()
        tree = ast.parse(file.read_text())
        for statement in ast.walk(tree):
            if isinstance(statement, ast.ImportFrom) and statement.module:
                target = statement.module
                if statement.level == 1:
                    edges.add(target.split(".")[0])
                elif target.startswith("telerop."):
                    edges.add(target.split(".")[1])
            if isinstance(statement, ast.Import):
                for alias in statement.names:
                    if alias.name.startswith("telerop."):
                        edges.add(alias.name.split(".")[1])
        graph[file.stem] = edges & names
    return graph


def unreachable(graph: Mapping[str, set[str]], roots: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    pending = list(roots)
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        seen.add(name)
        pending.extend(graph.get(name, set()) - seen)
    return sorted(graph.keys() - seen)


def function_bodies(path: Path) -> Iterator[tuple[int, str]]:
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            structural = ast.Module(body=node.body, type_ignores=[])
            if sum(isinstance(child, ast.stmt) for child in ast.walk(structural)) >= 5:
                yield node.lineno, hashlib.sha256(ast.dump(structural).encode()).hexdigest()


def forbidden_prose() -> dict[str, re.Pattern[str]]:
    home = r"(?:Users|home|private|opt|tmp|var)"
    return {
        "machine_path": re.compile(r"(?<![A-Za-z0-9])/" + home + r"/|[A-Za-z]:\\[A-Za-z]"),
        "email": re.compile(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}"),
        "orcid": re.compile(r"\b\d{4}-\d{4}-\d{4}-\d{3}[\dX]\b"),
        "private_material": re.compile(r"-{5}BEGIN [A-Z ]*PRIVATE KEY-{5}"),
        "credential": re.compile(r"(?:gh[pousr]_|sk-[a-zA-Z])" + r"[A-Za-z0-9_\-]{20,}"),
    }


def content_findings(root: Path, files: Sequence[Path]) -> list[Finding]:
    findings = []
    patterns = forbidden_prose()
    for path in files:
        relative = path.relative_to(root).as_posix()
        other_markdown = path.suffix.lower() == ".md" and relative != "README.md"
        if other_markdown or any(p in {".github", "workflows"} for p in path.parts):
            findings.append(Finding(relative, "excluded_format", None))
        if path.suffix in {".pt", ".pyc", ".pem"}:
            findings.append(Finding(relative, "unexpected_binary", None))
            continue
        for i, line in enumerate(path.read_text().splitlines(), 1):
            for category, expression in patterns.items():
                if expression.search(line):
                    findings.append(Finding(relative, category, i))
    return findings


def source_findings(root: Path, sources: Sequence[Path]) -> list[Finding]:
    findings = []
    copies: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for path in sources:
        relative = path.relative_to(root).as_posix()
        tree = ast.parse(path.read_text())
        tokens = tokenize.tokenize(io.BytesIO(path.read_bytes()).readline)
        for tok in tokens:
            if tok.type == tokenize.COMMENT:
                findings.append(Finding(relative, "comment", tok.start[0]))
        for node in ast.walk(tree):
            if isinstance(node, ast.Pass):
                findings.append(Finding(relative, "empty_statement", node.lineno))
            if isinstance(node, ast.If) and isinstance(node.test, ast.Constant):
                findings.append(Finding(relative, "constant_branch", node.lineno))
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                body = [
                    n
                    for n in node.body
                    if not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant))
                ]
                if not body:
                    findings.append(Finding(relative, "empty_body", node.lineno))
        for lineno, signature in function_bodies(path):
            copies[signature].append((relative, lineno))
    for matches in copies.values():
        if len(matches) > 1:
            findings.extend(Finding(file, "identical_function_body", line) for file, line in matches)
    return findings


def inspect_release(root: Path) -> dict[str, object]:
    files = list(release_files(root))
    main = sorted((root / "telerop").glob("*.py"))
    findings = content_findings(root, files) + source_findings(root, main)
    graph = import_graph(root / "telerop")
    return {
        "application": asdict(source_size(main)),
        "unreachable_modules": unreachable(graph, ["__main__", "__init__"]),
        "findings": [asdict(f) for f in findings],
    }


def verify_release(root: Path) -> dict[str, object]:
    with (root / INDEX).open() as stream:
        index = json.load(stream)
    declared = [FileRecord(**entry) for entry in index["files"]]
    differences = compare_records(inventory(root), declared)
    inspection = inspect_release(root)
    clean = (
        not any(differences.values())
        and not inspection["findings"]
        and not inspection["unreachable_modules"]
    )
    return {"status": "PASS" if clean else "FAIL", "differences": differences, "inspection": inspection}

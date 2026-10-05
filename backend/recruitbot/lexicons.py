"""Lexicon loaders (data/lexicons/). Lines starting with '#' and blank lines are ignored in .txt files."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import yaml

from .text_utils import tsr_tokens


@lru_cache(maxsize=64)
def load_lines(path: str) -> tuple[str, ...]:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"lexicon not found: {p}")
    out = []
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line and not line.startswith("#"):
            out.append(line)
    return tuple(out)


@lru_cache(maxsize=16)
def load_yaml(path: str):
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"lexicon not found: {p}")
    return yaml.safe_load(p.read_text(encoding="utf-8"))


@lru_cache(maxsize=8)
def load_jsonl(path: str) -> tuple[dict, ...]:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"lexicon not found: {p}")
    return tuple(json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip())


def normalize_header(text: str) -> str:
    return " ".join(tsr_tokens(text))


@lru_cache(maxsize=4)
def load_headers(path: str) -> tuple[tuple[str, str], ...]:
    """Header dictionary H as (normalized header, canonical section) pairs, in file order."""
    data = load_yaml(path)
    headers = data["headers"]
    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    for raw, canonical in headers.items():
        norm = normalize_header(str(raw))
        if norm in seen:
            raise ValueError(f"duplicate normalized header {norm!r} in {path}")
        seen.add(norm)
        out.append((norm, str(canonical)))
    return tuple(out)

"""Prompt registry (spec Section 11): every prompt is a versioned file under prompts/; its SHA-256 is
recorded on every call. No prompt strings live in code."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from jinja2 import Environment, StrictUndefined

_EXTENSIONS = (".txt", ".jinja")


@dataclass(frozen=True)
class Prompt:
    prompt_id: str
    path: Path
    template: str
    sha256: str


class PromptRegistry:
    def __init__(self, prompts_dir: Path):
        self.prompts_dir = Path(prompts_dir)
        if not self.prompts_dir.is_dir():
            raise FileNotFoundError(f"prompts directory not found: {self.prompts_dir}")
        self._env = Environment(undefined=StrictUndefined, keep_trailing_newline=False, autoescape=False)

    def get(self, prompt_id: str) -> Prompt:
        candidates = [self.prompts_dir / f"{prompt_id}{ext}" for ext in _EXTENSIONS]
        found = [p for p in candidates if p.is_file()]
        if not found:
            raise KeyError(f"unknown prompt id {prompt_id!r} (looked for {[str(c) for c in candidates]})")
        if len(found) > 1:
            raise KeyError(f"ambiguous prompt id {prompt_id!r}: {[str(f) for f in found]}")
        data = found[0].read_bytes()
        return Prompt(prompt_id, found[0], data.decode("utf-8"), hashlib.sha256(data).hexdigest())

    def render(self, prompt_id: str, variables: dict[str, Any]) -> tuple[Prompt, str]:
        prompt = self.get(prompt_id)
        rendered = self._env.from_string(prompt.template).render(**variables)
        return prompt, rendered.strip()

    def all_hashes(self) -> dict[str, str]:
        out: dict[str, str] = {}
        for path in sorted(self.prompts_dir.rglob("*")):
            if path.is_file() and path.suffix in _EXTENSIONS:
                rel = path.relative_to(self.prompts_dir).with_suffix("").as_posix()
                out[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
        return out


@lru_cache(maxsize=4)
def get_registry(prompts_dir: str) -> PromptRegistry:
    return PromptRegistry(Path(prompts_dir))

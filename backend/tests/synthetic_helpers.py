"""Test-only stubs (synthetic; never used by production code paths)."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

from recruitbot.llm.base import LLMUnavailableError, RawCompletion


class SyntheticScriptedProvider:
    """Returns scripted responses in order; records every prompt it receives."""

    name = "synthetic"
    model = "synthetic-model"

    def __init__(self, responses: Iterable[str | Exception | Callable[[str], str]]):
        self._responses = list(responses)
        self.prompts: list[str] = []
        self.temperatures: list[float] = []

    def complete(self, prompt: str, temperature: float) -> RawCompletion:
        self.prompts.append(prompt)
        self.temperatures.append(temperature)
        if not self._responses:
            raise AssertionError("SyntheticScriptedProvider ran out of scripted responses")
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        text = item(prompt) if callable(item) else item
        return RawCompletion(text=text, model=self.model, params={"temperature": temperature},
                             metadata={"synthetic": True})

    def identity(self) -> dict[str, Any]:
        return {"provider": self.name, "model": self.model}


class SyntheticRoutingProvider:
    """Answers by looking up the first registered marker found in the prompt (test-only)."""

    name = "synthetic"
    model = "synthetic-model"

    def __init__(self, routes: list[tuple[str, Callable[[str], str] | str]]):
        self.routes = routes
        self.prompts: list[str] = []

    def complete(self, prompt: str, temperature: float) -> RawCompletion:
        self.prompts.append(prompt)
        for marker, reply in self.routes:
            if marker in prompt:
                text = reply(prompt) if callable(reply) else reply
                return RawCompletion(text=text, model=self.model, params={"temperature": temperature})
        raise AssertionError(f"no synthetic route matched prompt starting {prompt[:120]!r}")

    def identity(self) -> dict[str, Any]:
        return {"provider": self.name, "model": self.model}


def unavailable(msg: str = "connection refused") -> LLMUnavailableError:
    return LLMUnavailableError(msg)

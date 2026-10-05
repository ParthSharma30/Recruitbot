"""Provider-independent types for the LLM layer (spec Section 11)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


class LLMUnavailableError(RuntimeError):
    """The provider could not be reached or returned a transport-level error."""


class CloudNotPermittedError(RuntimeError):
    """A cloud call was requested without OPENAI_API_KEY or without allow_cloud=true."""


@dataclass(frozen=True)
class RawCompletion:
    text: str
    model: str
    params: dict[str, Any]
    metadata: dict[str, Any] = field(default_factory=dict)  # e.g. Ollama digest, OpenAI system_fingerprint


class LLMProvider(Protocol):
    name: str
    model: str

    def complete(self, prompt: str, temperature: float) -> RawCompletion: ...

    def identity(self) -> dict[str, Any]:
        """Model identifiers for the run manifest (name, tag/snapshot, digest)."""
        ...


@dataclass
class LLMResponse:
    """Result of LLMClient.generate. ``ok=False`` is a structured failure: ``parsed`` is None and no
    fallback content is ever fabricated."""

    text: str
    parsed: Any
    model: str
    params: dict[str, Any]
    latency_ms: float
    prompt_sha256: str
    prompt_id: str
    ok: bool
    error: str | None = None
    attempts: int = 1
    first_attempt_valid: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

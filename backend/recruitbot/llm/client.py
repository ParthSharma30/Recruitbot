"""LLMClient: the single entry point for LLM calls (spec Section 11).

``generate(prompt_id, variables, temperature, json_schema=None)`` renders a prompt file, calls the
provider, strips scratchpad/code fences, parses and validates; on failure it retries up to
``json_retry_attempts`` times with the validation error appended, then returns a structured failure.
Every attempt is appended to the call log. Fallback content is never fabricated.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, ValidationError

from .base import LLMProvider, LLMResponse, LLMUnavailableError, RawCompletion
from .call_log import CallLogger
from .json_utils import parse_json_object, strip_scratchpad
from .prompts import PromptRegistry

RETRY_PROMPT_ID = "_retry_invalid_output"

# A validator receives the parsed object (json mode) or the scratchpad-stripped text (text mode) and
# returns the (optionally transformed) value, or raises ValueError with a human-readable reason.
Validator = Callable[[Any], Any]


class LLMClient:
    def __init__(self, provider: LLMProvider, registry: PromptRegistry, logger: CallLogger,
                 retry_attempts: int, context: dict[str, Any] | None = None):
        self.provider = provider
        self.registry = registry
        self.logger = logger
        self.retry_attempts = retry_attempts
        self.context = context or {}

    # ------------------------------------------------------------------ public API

    def generate(self, prompt_id: str, variables: dict[str, Any], temperature: float,
                 json_schema: type[BaseModel] | None = None, validator: Validator | None = None,
                 purpose: str | None = None) -> LLMResponse:
        prompt, rendered = self.registry.render(prompt_id, variables)
        current = rendered
        errors: list[str] = []
        total_ms = 0.0
        last: RawCompletion | None = None
        for attempt in range(1, self.retry_attempts + 2):
            start = time.perf_counter()
            try:
                last = self.provider.complete(current, temperature)
            except LLMUnavailableError as exc:
                total_ms += (time.perf_counter() - start) * 1000
                self._log(prompt_id, prompt.sha256, current, None, None, attempt, temperature,
                          f"provider_error: {exc}", total_ms, purpose)
                return LLMResponse(text="", parsed=None, model=self.provider.model, params={},
                                   latency_ms=total_ms, prompt_sha256=prompt.sha256, prompt_id=prompt_id,
                                   ok=False, error=f"provider_error: {exc}", attempts=attempt)
            elapsed = (time.perf_counter() - start) * 1000
            total_ms += elapsed
            try:
                parsed = self._parse_and_validate(last.text, json_schema, validator)
            except ValueError as exc:
                reason = str(exc)
                errors.append(reason)
                self._log(prompt_id, prompt.sha256, current, last, None, attempt, temperature,
                          f"invalid: {reason}", elapsed, purpose)
                if attempt <= self.retry_attempts:
                    _, suffix = self.registry.render(
                        RETRY_PROMPT_ID, {"error": reason, "previous_response": strip_scratchpad(last.text)})
                    current = f"{rendered}\n\n{suffix}"
                continue
            self._log(prompt_id, prompt.sha256, current, last, parsed, attempt, temperature, "valid",
                      elapsed, purpose)
            return LLMResponse(text=last.text, parsed=parsed, model=last.model, params=last.params,
                               latency_ms=total_ms, prompt_sha256=prompt.sha256, prompt_id=prompt_id,
                               ok=True, attempts=attempt, first_attempt_valid=(attempt == 1),
                               metadata=last.metadata)
        assert last is not None
        return LLMResponse(text=last.text, parsed=None, model=last.model, params=last.params,
                           latency_ms=total_ms, prompt_sha256=prompt.sha256, prompt_id=prompt_id, ok=False,
                           error=f"invalid after {self.retry_attempts + 1} attempts: {errors[-1]}",
                           attempts=self.retry_attempts + 1, metadata=last.metadata)

    def complete_rendered(self, prompt_id: str, prompt_sha256: str, rendered: str, temperature: float,
                          validator: Validator | None, purpose: str | None = None) -> tuple[RawCompletion, Any]:
        """Single call for a prompt rendered elsewhere (LangChain ConversationChain, Section 9.2).

        Logs the call and returns (raw completion, validated value). Raises ValueError if validation
        fails (the caller owns the retry loop) and LLMUnavailableError if the provider fails.
        """
        start = time.perf_counter()
        try:
            raw = self.provider.complete(rendered, temperature)
        except LLMUnavailableError as exc:
            self._log(prompt_id, prompt_sha256, rendered, None, None, 1, temperature,
                      f"provider_error: {exc}", (time.perf_counter() - start) * 1000, purpose)
            raise
        elapsed = (time.perf_counter() - start) * 1000
        try:
            value = self._parse_and_validate(raw.text, None, validator)
        except ValueError as exc:
            self._log(prompt_id, prompt_sha256, rendered, raw, None, 1, temperature, f"invalid: {exc}",
                      elapsed, purpose)
            raise
        self._log(prompt_id, prompt_sha256, rendered, raw, value, 1, temperature, "valid", elapsed, purpose)
        return raw, value

    # ------------------------------------------------------------------ internals

    @staticmethod
    def _parse_and_validate(text: str, json_schema: type[BaseModel] | None,
                            validator: Validator | None) -> Any:
        if json_schema is not None:
            obj = parse_json_object(text)
            try:
                value: Any = json_schema.model_validate(obj)
            except ValidationError as exc:
                problems = "; ".join(
                    f"{'.'.join(str(p) for p in e['loc']) or '<root>'}: {e['msg']}" for e in exc.errors())
                raise ValueError(f"schema validation failed: {problems}") from None
        else:
            value = strip_scratchpad(text)
            if not value:
                raise ValueError("empty response after removing the scratchpad")
        if validator is not None:
            value = validator(value)
        return value

    def _log(self, prompt_id: str, prompt_sha: str, rendered: str, raw: RawCompletion | None, parsed: Any,
             attempt: int, temperature: float, status: str, latency_ms: float, purpose: str | None) -> None:
        self.logger.log({
            **self.context,
            "purpose": purpose,
            "prompt_id": prompt_id,
            "prompt_sha256": prompt_sha,
            "attempt": attempt,
            "retry_prompt_sha256": self.registry.get(RETRY_PROMPT_ID).sha256 if attempt > 1 else None,
            "provider": self.provider.name,
            "model": raw.model if raw else self.provider.model,
            "params": raw.params if raw else {"temperature": temperature},
            "provider_metadata": raw.metadata if raw else {},
            "rendered_prompt": rendered,
            "raw_response": raw.text if raw else None,
            "parsed_output": parsed.model_dump() if isinstance(parsed, BaseModel) else parsed,
            "latency_ms": round(latency_ms, 3),
            "validation_status": status,
        })

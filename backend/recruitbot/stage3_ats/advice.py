"""LLM corrective advice for failed criteria (spec 8.3). Advice is never invented: if the model's output does
not validate after the retries, llm_explanations_valid=false and only the rule evidence is shown."""

from __future__ import annotations

import re

from pydantic import BaseModel, ConfigDict

from ..llm.client import LLMClient
from ..schemas import CriterionResult

PROMPT_ID = "ats_advice"
_SENTENCE_BREAK = re.compile(r"[.!?][\"')\]]*\s+\S")


class AdviceItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    criterion_id: str
    advice: str


class AdviceOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    failures: list[AdviceItem]


def is_single_sentence(text: str) -> bool:
    t = text.strip()
    return bool(t) and "\n" not in t and _SENTENCE_BREAK.search(t) is None


def validate_advice(output: AdviceOutput, failed_ids: list[str], max_words: int) -> AdviceOutput:
    ids = [f.criterion_id for f in output.failures]
    unknown = sorted(set(ids) - set(failed_ids))
    if unknown:
        raise ValueError(f"unknown criterion_id(s) {unknown}; allowed: {failed_ids}")
    dups = sorted({i for i in ids if ids.count(i) > 1})
    if dups:
        raise ValueError(f"duplicated criterion_id(s) {dups}")
    missing = [i for i in failed_ids if i not in ids]
    if missing:
        raise ValueError(f"missing criterion_id(s) {missing}")
    for f in output.failures:
        if not is_single_sentence(f.advice):
            raise ValueError(f"advice for {f.criterion_id} must be a single sentence")
        n = len(f.advice.split())
        if n > max_words:
            raise ValueError(f"advice for {f.criterion_id} has {n} words (max {max_words})")
    return output


def request_advice(client: LLMClient, resume_text: str, failed: list[CriterionResult], temperature: float,
                   max_words: int) -> tuple[dict[str, str] | None, str]:
    """Returns ({criterion_id: advice} or None, status)."""
    if not failed:
        return {}, "no_failed_criteria"
    ids = [c.id for c in failed]
    resp = client.generate(
        PROMPT_ID,
        {"failed": [{"id": c.id, "name": c.name, "evidence": c.evidence} for c in failed],
         "resume_text": resume_text},
        temperature,
        json_schema=AdviceOutput,
        validator=lambda out: validate_advice(out, ids, max_words),
        purpose="ats_advice",
    )
    if not resp.ok:
        return None, f"invalid: {resp.error}"
    return {f.criterion_id: f.advice.strip() for f in resp.parsed.failures}, (
        "valid" if resp.first_attempt_valid else f"valid_after_retry: attempts={resp.attempts}")

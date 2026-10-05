"""Reference (ideal) answer generation (spec 10.3), validated with the system's own metric regex and hedge
lexicon: at least 3 quantified details, no hedges, and all four STAR parts for behavioral questions."""

from __future__ import annotations

from collections.abc import Callable

from pydantic import BaseModel, ConfigDict, field_validator

from ..llm.client import LLMClient

PROMPT_ID = "reference_answer"


class RefStar(BaseModel):
    model_config = ConfigDict(extra="forbid")
    situation: str
    task: str
    action: str
    result: str

    @field_validator("situation", "task", "action", "result")
    @classmethod
    def _non_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("every STAR component must be non-empty")
        return v.strip()

    def text(self) -> str:
        return " ".join([self.situation, self.task, self.action, self.result])


class RefPlain(BaseModel):
    model_config = ConfigDict(extra="forbid")
    reference_answer: str

    def text(self) -> str:
        return self.reference_answer.strip()


def make_validator(count_metrics: Callable[[str], int], find_hedges: Callable[[str], list[str]], min_metrics: int):
    def validate(obj: RefStar | RefPlain) -> str:
        text = obj.text()
        if not text:
            raise ValueError("reference answer is empty")
        n_metric = count_metrics(text)
        if n_metric < min_metrics:
            raise ValueError(f"reference answer has {n_metric} quantified detail(s); at least {min_metrics} required "
                             "(use digits: %, currency, 3x, or a count followed by a unit)")
        hedges = find_hedges(text)
        if hedges:
            words = ", ".join(sorted({f'"{h}"' for h in hedges}))
            raise ValueError(f"reference answer contains {len(hedges)} hedge word(s) ({words}); rewrite without them")
        return text
    return validate


def generate_reference(client: LLMClient | None, question: str, pool: str, clauses: list[str], temperature: float,
                       count_metrics: Callable[[str], int], find_hedges: Callable[[str], list[str]],
                       min_metrics: int) -> tuple[str | None, str]:
    if client is None:
        return None, "invalid: no LLM client available"
    star = pool == "behavioral"
    resp = client.generate(PROMPT_ID, {"question": question, "pool": pool, "clauses": clauses, "star": star},
                           temperature, json_schema=RefStar if star else RefPlain,
                           validator=make_validator(count_metrics, find_hedges, min_metrics),
                           purpose="reference_answer")
    if not resp.ok:
        return None, f"invalid: {resp.error}"
    return resp.parsed, "valid" if resp.first_attempt_valid else f"valid_after_retry: attempts={resp.attempts}"

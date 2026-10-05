"""STAR span extraction with verbatim validation (spec 10.1)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from ..llm.client import LLMClient
from ..schemas import StarSpans
from ..text_utils import collapse_ws
from .dimensions import STAR_KEYS

PROMPT_ID = "star_extract"


class StarOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    situation: str
    task: str
    action: str
    result: str


def verbatim_filter(spans: StarOutput, answer: str) -> tuple[StarSpans, dict[str, str]]:
    """Keep a non-empty span only if, after whitespace normalization, it is an exact substring of the answer;
    otherwise set it to "" and flag it ``non_verbatim_rejected``."""
    norm_answer = collapse_ws(answer)
    kept: dict[str, str] = {}
    flags: dict[str, str] = {}
    for key in STAR_KEYS:
        span = collapse_ws(getattr(spans, key))
        if not span:
            kept[key], flags[key] = "", "empty"
        elif span in norm_answer:
            kept[key], flags[key] = span, "verbatim"
        else:
            kept[key], flags[key] = "", "non_verbatim_rejected"
    return StarSpans(**kept), flags


def extract_star(client: LLMClient, question: str, answer: str, temperature: float,
                 prompt_id: str = PROMPT_ID) -> tuple[StarSpans, dict[str, str], bool]:
    """Returns (spans, flags, extraction_valid). Non-verbatim spans are rejected, not retried (spec 10.1)."""
    resp = client.generate(prompt_id, {"question": question, "answer": answer}, temperature,
                           json_schema=StarOutput, purpose="star_extract")
    if not resp.ok:
        return StarSpans(), {k: "extraction_failed" for k in STAR_KEYS}, False
    spans, flags = verbatim_filter(resp.parsed, answer)
    return spans, flags, True

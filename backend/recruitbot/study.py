"""Study helpers shared by the API and the evaluation harness: SUS formula (spec 15.8), the screening criteria and
the background questionnaire (addendum 12.2)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict

SUS_ITEMS = 10


def sus_score(responses: list[int]) -> float:
    """System Usability Scale (spec 15.8): odd items contribute (score − 1), even items (5 − score); sum × 2.5.
    ``responses`` are the 10 item scores (1–5) in questionnaire order."""
    if len(responses) != SUS_ITEMS:
        raise ValueError(f"SUS needs exactly {SUS_ITEMS} responses, got {len(responses)}")
    if any(not isinstance(r, int) or not 1 <= r <= 5 for r in responses):
        raise ValueError("SUS responses must be integers from 1 to 5")
    total = sum((r - 1) if i % 2 == 0 else (5 - r) for i, r in enumerate(responses))
    return total * 2.5


# ---------------------------------------------------------------------------------------------- screening

# Copied from the ethics application (addendum 12.2). Inclusion criteria must be answered "yes", exclusion
# criteria "no". IN6 applies to the interview study only.
SCREENING_CRITERIA: list[dict] = [
    {"id": "IN1", "kind": "inclusion", "studies": ["interview", "resume"], "text": "I am 18 years old or older."},
    {"id": "IN2", "kind": "inclusion", "studies": ["interview", "resume"],
     "text": "I am a final- or penultimate-year UG/PG student, or a graduate with 5 years of work experience or less."},
    {"id": "IN3", "kind": "inclusion", "studies": ["interview", "resume"],
     "text": "I am targeting software engineering, data science or business consulting roles."},
    {"id": "IN4", "kind": "inclusion", "studies": ["interview", "resume"],
     "text": "I have an English resume in PDF or DOCX format."},
    {"id": "IN5", "kind": "inclusion", "studies": ["interview", "resume"], "text": "I can type in English."},
    {"id": "IN6", "kind": "inclusion", "studies": ["interview"], "text": "I can attend all four study visits."},
    {"id": "EX1", "kind": "exclusion", "studies": ["interview", "resume"],
     "text": "I am a member of the research team, or I built or rate for this system."},
    {"id": "EX2", "kind": "exclusion", "studies": ["interview", "resume"],
     "text": "I am currently taught, supervised or graded by any investigator of this study."},
    {"id": "EX3", "kind": "exclusion", "studies": ["interview", "resume"],
     "text": "I took part in the pilot of this study."},
    {"id": "EX4", "kind": "exclusion", "studies": ["interview", "resume"],
     "text": "I am unwilling to have my resume text processed by the system."},
]


def evaluate_screening(study: str, answers: dict[str, bool]) -> tuple[bool, list[str]]:
    """Returns (eligible, failed criterion IDs). Every applicable criterion must be answered."""
    applicable = [c for c in SCREENING_CRITERIA if study in c["studies"]]
    missing = [c["id"] for c in applicable if c["id"] not in answers]
    if missing:
        raise ValueError(f"unanswered screening criteria: {missing}")
    failed = [c["id"] for c in applicable
              if (c["kind"] == "inclusion" and answers[c["id"]] is not True)
              or (c["kind"] == "exclusion" and answers[c["id"]] is not False)]
    return not failed, failed


# ---------------------------------------------------------------------------------------------- background

PNTS = "prefer_not_to_say"


class BackgroundAnswers(BaseModel):
    """Background questionnaire (addendum 12.2): every field optional, each with "prefer not to say"; no free
    text and no sensitive categories."""

    model_config = ConfigDict(extra="forbid")
    age_band: Literal["18-21", "22-25", "26-30", "31+", "prefer_not_to_say"] | None = None
    education_level: Literal["ug_final_year", "ug_penultimate_year", "pg", "graduate", "prefer_not_to_say"] | None = None
    work_experience_years: Literal["0", "<1", "1-2", "3-5", "prefer_not_to_say"] | None = None
    target_field: Literal["software_engineering", "data_science", "business_consulting", "prefer_not_to_say"] | None = None
    english_proficiency: Literal[1, 2, 3, 4, 5, "prefer_not_to_say"] | None = None


def background_options() -> dict[str, list]:
    """Allowed values per background field, derived from BackgroundAnswers (the single source of truth)."""
    from typing import get_args

    out: dict[str, list] = {}
    for name, field in BackgroundAnswers.model_fields.items():
        values: list = []
        for arg in get_args(field.annotation):
            values += list(get_args(arg))
        out[name] = values
    return out

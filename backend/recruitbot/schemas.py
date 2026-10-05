"""Pydantic v2 data contracts (spec Section 5).

These are the typed artifacts of Figure 1(a): R (ParsedResume), M (MatchResult), A (ATSResult),
q_t (Question) and f (FeedbackResult). Every stage consumes and produces these types only.
Fields beyond the spec's list are marked "addition" and are listed in docs/PAPER_DEVIATIONS.md.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

EntityLabel = Literal["ORG", "DATE", "GPE", "PERSON", "SKILL", "DEGREE"]
EntitySource = Literal["spacy_ner", "entity_ruler", "gazetteer_promotion"]
PoolName = Literal["technical", "behavioral", "situational", "followup"]
StarComponent = Literal["situation", "task", "action", "result"]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------- Stage 1 (R)


class Entity(_Model):
    text: str
    label: EntityLabel
    start_char: int
    end_char: int
    section: str
    source: EntitySource


class Bullet(_Model):
    id: str
    section: str
    text: str
    entry_id: str | None = None


class Section(_Model):
    canonical_name: str
    raw_header: str
    header_score: float  # sigma(l); 0.0 for the implicit leading "contact" section
    start_line: int  # index into ParsedResume.lines of the header line (or first line for "contact")
    end_line: int  # inclusive
    text: str  # body lines joined with "\n" (header line excluded)


class ExperienceEntry(_Model):
    id: str
    title: str
    company: str | None
    dates: list[str]
    bullet_ids: list[str]
    header_line: int  # addition: line index of the entry header


class Contact(_Model):
    email: str | None = None
    phone: str | None = None
    links: list[str] = Field(default_factory=list)


class ParsedResume(_Model):
    doc_id: str
    file_type: Literal["pdf", "docx"]
    page_count: int
    page_count_estimated: bool  # addition: True for DOCX (ceil(words/500))
    extracted_char_count: int
    word_count: int  # addition: word tokens in the extracted text (used by F4)
    file_format_valid: bool  # spec 6.1: False for scanned/unreadable PDFs
    lines: list[str]  # addition: normalized lines; Section.start_line/end_line index into this
    text: str  # addition: "\n".join(lines)
    sections: list[Section]
    entities: list[Entity]
    bullets: list[Bullet]
    experience_entries: list[ExperienceEntry]
    contact: Contact
    fonts: list[str]
    warnings: list[str]


# ---------------------------------------------------------------- Stage 2 (M)


class JDClause(_Model):
    index_k: int  # 1-based, in JD order
    text: str
    is_requirement_signal: bool
    weight_w_k: float


class ResumeUnit(_Model):  # addition: the r_i, so the gap list can show the best-matching line
    id: str
    kind: Literal["experience_bullet", "skills_line", "project_bullet"]
    text: str


class GapItem(_Model):
    index_k: int
    clause_text: str
    s_hat: float
    w_k: float
    wsgs: float
    best_resume_unit_id: str
    best_resume_text: str


class MatchResult(_Model):
    M: float
    clauses: list[JDClause]
    s_hat: list[float]
    best_resume_unit_id: list[str]
    wsgs: list[float]
    gap_list: list[GapItem]
    resume_units: list[ResumeUnit]  # addition


# ---------------------------------------------------------------- Stage 3 (A)


class CriterionResult(_Model):
    id: str
    name: str
    category: Literal["formatting", "keyword", "achievement", "language"]
    scoring_type: Literal["binary", "count", "ratio"]
    raw_value: float | None
    x: float
    weight: float
    evidence: str
    passed: bool
    llm_advice: str | None = None


class KeywordSets(_Model):  # addition: makes kappa auditable
    K_JD: list[str]
    K_res: list[str]
    matched: list[str]


class ATSResult(_Model):
    A: float
    kappa: float
    criteria: list[CriterionResult] = Field(min_length=18, max_length=18)
    category_subtotals: dict[str, float]
    llm_explanations_valid: bool
    llm_advice_status: str  # addition: "no_failed_criteria" | "valid" | "invalid: <reason>"
    CRI: float
    readiness_label: Literal["high", "not_high"]
    keywords: KeywordSets  # addition


# ---------------------------------------------------------------- Stage 4 (q_t)


class Question(_Model):
    id: str
    pool: PoolName
    text: str
    target_clause_ids: list[int]  # JD clause index_k values
    parent_question_id: str | None = None


class Turn(_Model):
    question: Question
    answer: str
    answer_id: str  # addition
    answer_wsgs_max: float | None  # None when the answer is empty
    answer_empty: bool  # spec 9.4
    followup_triggered: bool
    timestamp: str
    gap_clause_k: int | None = None  # addition: argmax_k WSGS_k for this answer (None if no target gap)
    followup_error: str | None = None  # addition: set when WSGS asked for a follow-up but generation failed


# ---------------------------------------------------------------- Stage 5 (f)


class StarSpans(_Model):
    situation: str = ""
    task: str = ""
    action: str = ""
    result: str = ""


class FeedbackResult(_Model):
    answer_id: str
    question_id: str  # addition
    pool: PoolName  # addition: spec 10.1 "store the question's pool type with it"
    star_spans: StarSpans
    star_validation_flags: dict[str, str]
    star_extraction_valid: bool  # addition: False if the LLM output never validated
    SCS: float | None  # None when STAR extraction failed (never guessed); see B-Feedback-1
    D_str: float | None
    D_rel: float
    D_spc: float
    D_con: float
    D_comp: float | None
    unclipped: dict[str, float]  # spec 10.2: unclipped D_str, D_rel, D_spc, D_con
    n_metric: int
    n_hedge: int
    n_filler: int
    n_tokens: int
    answer_empty: bool  # addition
    reference_answer: str | None
    reference_status: str  # addition: "valid" | "invalid: <reason>"
    bertscore_f1: float | None
    explanation: str
    explanation_source: Literal["llm", "template"]  # addition


# ---------------------------------------------------------------- Provenance


class RunManifest(_Model):
    run_id: str
    git_commit: str
    config_hash: str
    config_path: str  # addition
    package_versions: dict[str, str]
    model_identifiers: dict[str, Any]
    decoding_params: dict[str, Any]
    seeds: dict[str, int]
    hardware: dict[str, Any]
    input_file_hashes: dict[str, str]
    timestamp: str
    script: str  # addition: which harness script produced the run
    extra: dict[str, Any] = Field(default_factory=dict)  # addition (e.g. hypotheses.yaml hash)

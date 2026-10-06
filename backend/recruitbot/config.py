"""Loads config/default.yaml (spec Section 4). All tunable values are read through this module.

The YAML is validated against typed models with ``extra="forbid"`` so a typo in a key fails loudly
instead of silently falling back to a value hidden in code.
"""

from __future__ import annotations

import hashlib
import os
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "default.yaml"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)


class ParserConfig(_Strict):
    header_threshold: float
    header_dictionary: str
    min_text_chars_for_valid_pdf: int
    contact_lines_window: int
    pdf_x_tolerance: float
    pdf_y_tolerance: float
    header_max_tokens: int
    bullet_min_tokens_in_entries: int
    docx_words_per_page: int
    column_gap_min_pts: float
    column_min_share: float
    column_min_vertical_overlap: float
    skills_lexicon: str
    degree_patterns: str
    company_gazetteer: str
    spacy_model: str


class MatcherConfig(_Strict):
    embedding_model: str
    resume_units: list[Literal["experience_bullets", "skills_lines"]]
    include_projects: bool
    alpha: float
    lambda_: float = Field(alias="lambda")
    beta: float
    tau: float
    req_signal_tokens: list[str]
    min_clause_tokens: int
    clip_negative_similarity: bool
    skills_line_split_threshold: int
    skills_line_chunk_size: int
    jd_boilerplate_patterns: str
    embedding_batch_size: int
    heading_max_tokens: int


class ATSLexicons(_Strict):
    action_verbs: str
    impact_verbs: str
    scale_nouns: str
    synonyms: str
    generic_terms: str


class ATSConfig(_Strict):
    category_weights: dict[Literal["formatting", "keyword", "achievement", "language"], float]
    mu_v: float
    sentence_length_range: tuple[int, int]
    readability_fre_range: tuple[float, float]
    pass_threshold: float
    weight_sum_tolerance: float
    noun_chunk_token_range: tuple[int, int]
    job_title_max_tokens: int
    advice_max_words: int
    pdf_pages_full: tuple[int, int]
    pdf_pages_half: tuple[int, int]
    docx_words_full: tuple[int, int]
    docx_words_half: tuple[int, int]
    min_words: int
    fonts_full_max: int
    fonts_half: int
    year_range_excluded: tuple[int, int]
    scale_noun_window_tokens: int
    lexicons: ATSLexicons

    @model_validator(mode="after")
    def _all_categories(self) -> ATSConfig:
        missing = {"formatting", "keyword", "achievement", "language"} - set(self.category_weights)
        if missing:
            raise ValueError(f"ats.category_weights missing {sorted(missing)}")
        return self


class CRIConfig(_Strict):
    gamma: float
    high_readiness_threshold: float


class PoolSizes(_Strict):
    technical_max: int
    behavioral_min: int
    behavioral_max: int
    situational: int


class InterviewConfig(_Strict):
    memory_window_turns: int
    delta: float
    max_followups_per_question: int
    main_questions_per_session: int
    pool_sizes: PoolSizes
    target_clauses_per_question: int
    dedupe_similarity_threshold: float
    pool_rotation: list[Literal["technical", "behavioral", "situational"]]
    faiss_top_k: int
    interviewer_role: str
    behavioral_bank: str
    question_max_words: int


class BERTScoreConfig(_Strict):
    model_type: str
    lang: str
    rescale_with_baseline: bool
    idf: bool


class FeedbackConfig(_Strict):
    scs_weights: dict[Literal["situation", "task", "action", "result"], float]
    metric_divisor: float
    score_clip: tuple[float, float]
    bertscore: BERTScoreConfig
    hedges_lexicon: str
    fillers_lexicon: str
    explanation_sentences: tuple[int, int]
    reference_min_metrics: int


class LLMConfig(_Strict):
    provider: Literal["ollama", "openai"]
    ollama_model: str
    openai_model: str
    seed: int
    temperature_scoring: float
    temperature_generation: float
    num_ctx: int
    json_retry_attempts: int
    ollama_base_url: str
    request_timeout_s: float
    prompts_dir: str


class PrivacyConfig(_Strict):
    allow_cloud_default: bool
    store_original_uploads: bool
    session_retention_days: int
    sessions_dir: str
    retention_sweep_interval_hours: float


class ReproConfig(_Strict):
    global_seed: int
    bootstrap_resamples: int


class APIConfig(_Strict):
    max_upload_bytes: int
    frontend_origins: list[str]


class StudyConfig(_Strict):
    consent_text: str
    consent_approved: bool
    eval_dir: str
    screening_log: str
    flow_file: str
    analysis_lock_date: date | None = None


class AppConfig(_Strict):
    parser: ParserConfig
    matcher: MatcherConfig
    ats: ATSConfig
    cri: CRIConfig
    interview: InterviewConfig
    feedback: FeedbackConfig
    llm: LLMConfig
    privacy: PrivacyConfig
    reproducibility: ReproConfig
    api: APIConfig
    study: StudyConfig

    # Provenance (not part of the YAML).
    source_path: str = ""
    config_hash: str = ""

    def path(self, relative: str) -> Path:
        """Resolve a repository-relative path from the config."""
        p = Path(relative)
        return p if p.is_absolute() else REPO_ROOT / p


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> AppConfig:
    """Load and validate a config file. ``overrides`` is a nested dict merged over the YAML (used by the
    sensitivity analysis to vary one parameter at a time); the hash then covers the override too."""
    cfg_path = Path(path or os.environ.get("RECRUITBOT_CONFIG") or DEFAULT_CONFIG_PATH)
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    digest = _file_sha256(cfg_path)
    if overrides:
        raw = _deep_merge(raw, overrides)
        digest = hashlib.sha256((digest + repr(sorted(_flatten(overrides).items()))).encode()).hexdigest()
    env_url = os.environ.get("OLLAMA_BASE_URL")
    if env_url:
        raw["llm"]["ollama_base_url"] = env_url
    return AppConfig.model_validate({**raw, "source_path": str(cfg_path), "config_hash": digest})


def _deep_merge(base: dict, extra: dict) -> dict:
    out = dict(base)
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _flatten(d: dict, prefix: str = "") -> dict:
    flat: dict = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            flat.update(_flatten(v, key + "."))
        else:
            flat[key] = v
    return flat


@lru_cache(maxsize=1)
def get_config() -> AppConfig:
    """Process-wide configuration (default file or $RECRUITBOT_CONFIG)."""
    return load_config()

"""Stage 3 orchestrator: 18 rule criteria -> A, κ, optional LLM advice, then CRI (spec 8, 7.3)."""

from __future__ import annotations

from spacy.language import Language
from spacy.tokens import Doc

from ..config import AppConfig
from ..lexicons import load_lines, load_yaml
from ..llm.client import LLMClient
from ..schemas import ATSResult, CriterionResult, JDClause, KeywordSets, ParsedResume
from ..stage2_matcher.formulas import cri, readiness_label
from ..text_utils import collapse_ws, count_words, nfkc
from .advice import request_advice
from .criteria import CRITERIA, ATSInputs, BulletFeatures
from .keywords import (
    candidate_name_tokens,
    doc_token_sequences,
    keyword_set,
    keyword_source_text,
    remove_name_tokens,
)
from .metrics_regex import find_metrics

BULLET_SECTIONS = ("experience", "projects")
PASSIVE_DEPS = {"auxpass", "nsubjpass"}


class ATSValidationError(ValueError):
    """κ is undefined (|K_JD| = 0) or another input makes A undefined."""


def criterion_weights(cfg: AppConfig) -> dict[str, float]:
    counts: dict[str, int] = {}
    for _, _, cat, _, _ in CRITERIA:
        counts[cat] = counts.get(cat, 0) + 1
    return {cid: cfg.ats.category_weights[cat] / counts[cat] for cid, _, cat, _, _ in CRITERIA}


def aggregate_A(xs: dict[str, float], weights: dict[str, float], tolerance: float) -> float:
    """A = (Σ w_i x_i / Σ w_i) × 100, with Σ w_i asserted to be 1 within ``tolerance``."""
    total = sum(weights.values())
    if abs(total - 1.0) > tolerance:
        raise AssertionError(f"criterion weights sum to {total!r}, not 1")
    return sum(weights[k] * xs[k] for k in weights) / total * 100.0


def default_job_title(jd_text: str, max_tokens: int) -> str | None:
    """The first non-empty JD line with at most ``max_tokens`` tokens (spec 8.2, K3)."""
    for raw in nfkc(jd_text).splitlines():
        line = collapse_ws(raw)
        if line and count_words(line) <= max_tokens:
            return line
    return None


def _first_token(doc: Doc):
    for tok in doc:
        if not (tok.is_punct or tok.is_space):
            return tok
    return None


class ATSScorer:
    def __init__(self, cfg: AppConfig, nlp: Language, cache: bool = False):
        """``cache=True`` (batch evaluation only, Phase P15) reuses the resume-side and JD-side features computed by
        exactly the same calls within this object; results are identical. Off by default (the API and the latency
        evaluation measure uncached work)."""
        self.cfg = cfg
        self.nlp = nlp
        self._cache: dict | None = {} if cache else None
        lex = cfg.ats.lexicons
        self.action_verbs = frozenset(v.lower() for v in load_lines(str(cfg.path(lex.action_verbs))))
        self.impact_verbs = frozenset(v.lower() for v in load_lines(str(cfg.path(lex.impact_verbs))))
        self.scale_nouns = frozenset(v.lower() for v in load_lines(str(cfg.path(lex.scale_nouns))))
        self.generic = frozenset(v.lower() for v in load_lines(str(cfg.path(lex.generic_terms))))
        self.synonyms = {str(k).lower(): str(v).lower()
                         for k, v in load_yaml(str(cfg.path(lex.synonyms)))["synonyms"].items()}
        self.weights = criterion_weights(cfg)

    # ------------------------------------------------------------------ feature preparation

    def metrics(self, text: str):
        a = self.cfg.ats
        return find_metrics(text, self.scale_nouns, a.scale_noun_window_tokens, tuple(a.year_range_excluded))

    def bullet_features(self, texts: list[str]) -> list[BulletFeatures]:
        feats = []
        for text, doc in zip(texts, self.nlp.pipe(texts), strict=True):
            first = _first_token(doc)
            feats.append(BulletFeatures(
                text=text, metrics=self.metrics(text),
                first_lemma=first.lemma_.lower() if first is not None else "",
                lowers={t.lower_ for t in doc}, lemmas={t.lemma_.lower() for t in doc},
                passive=any(t.dep_ in PASSIVE_DEPS for t in doc), token_seqs=doc_token_sequences(doc)))
        return feats

    def _memo(self, key: tuple, compute):
        if self._cache is None:
            return compute()
        if key not in self._cache:
            if len(self._cache) > 4096:
                self._cache.clear()
            self._cache[key] = compute()
        return self._cache[key]

    def _k_jd(self, jd_text: str, clauses: list[JDClause]) -> set[str]:
        lo_hi = tuple(self.cfg.ats.noun_chunk_token_range)
        jd_doc = self.nlp(nfkc(jd_text))
        clause_docs = list(self.nlp.pipe([c.text for c in clauses]))
        return keyword_set([jd_doc], clause_docs, self.generic, lo_hi)

    def _k_res(self, parsed: ParsedResume) -> set[str]:
        lo_hi = tuple(self.cfg.ats.noun_chunk_token_range)
        res_doc = self.nlp(keyword_source_text(parsed, self.nlp))  # Phase P13.2: no contact section, names or contact details
        return keyword_set([res_doc], [res_doc], self.generic, lo_hi)

    def keyword_sets(self, parsed: ParsedResume, jd_text: str, clauses: list[JDClause]) -> tuple[set[str], set[str]]:
        k_jd = self._memo(("k_jd", jd_text, tuple(c.text for c in clauses)), lambda: self._k_jd(jd_text, clauses))
        k_res = self._memo(("k_res", parsed.model_dump_json()), lambda: self._k_res(parsed))
        return set(k_jd), set(k_res)

    def prepare(self, parsed: ParsedResume, jd_text: str, clauses: list[JDClause],
                job_title: str | None) -> ATSInputs:
        bullets = [b.text for b in parsed.bullets if b.section in BULLET_SECTIONS]
        k_jd, k_res = self.keyword_sets(parsed, jd_text, clauses)
        if not k_jd:
            raise ATSValidationError("K_JD is empty: no skills or keyword noun chunks found in the job "
                                     "description, so kappa (K1) is undefined")
        title = (job_title or "").strip() or default_job_title(jd_text, self.cfg.ats.job_title_max_tokens)
        resume_titles = [e.title for e in parsed.experience_entries if e.title]
        summary = next((s for s in parsed.sections if s.canonical_name == "summary"), None)
        if summary is not None:
            first_line = next((ln.strip() for ln in summary.text.split("\n") if ln.strip()), None)
            if first_line:
                resume_titles.append(first_line)
        names = candidate_name_tokens(parsed)  # Phase P13.2: the candidate's name never counts for K3 either
        resume_titles = [t for t in (remove_name_tokens(t, names) for t in resume_titles) if t]
        feats = self._memo(("bullets", tuple(bullets)), lambda: self.bullet_features(bullets))
        return ATSInputs(parsed=parsed, bullets=list(feats), job_title=title,
                         resume_titles=resume_titles, K_JD=k_jd, K_res=k_res, synonyms=self.synonyms,
                         action_verbs=self.action_verbs, impact_verbs=self.impact_verbs)

    # ------------------------------------------------------------------ scoring

    def evaluate(self, inputs: ATSInputs) -> list[CriterionResult]:
        out = []
        for cid, name, cat, stype, fn in CRITERIA:
            raw, x, evidence = fn(inputs, self.cfg.ats, self.cfg.parser)
            if not 0.0 <= x <= 1.0:
                raise AssertionError(f"{cid} produced x={x} outside [0, 1]")
            out.append(CriterionResult(id=cid, name=name, category=cat, scoring_type=stype, raw_value=raw,
                                       x=x, weight=self.weights[cid], evidence=evidence,
                                       passed=x >= self.cfg.ats.pass_threshold))
        return out

    def category_subtotals(self, criteria: list[CriterionResult]) -> dict[str, float]:
        """Per-category score on 0–100: Σ_cat w·x / Σ_cat w × 100."""
        subtotals = {}
        for cat in self.cfg.ats.category_weights:
            items = [c for c in criteria if c.category == cat]
            w = sum(c.weight for c in items)
            subtotals[cat] = sum(c.weight * c.x for c in items) / w * 100.0
        return subtotals

    def score(self, parsed: ParsedResume, jd_text: str, clauses: list[JDClause], job_title: str | None, M: float,
              client: LLMClient | None) -> ATSResult:
        inputs = self.prepare(parsed, jd_text, clauses, job_title)
        criteria = self.evaluate(inputs)
        A = aggregate_A({c.id: c.x for c in criteria}, self.weights, self.cfg.ats.weight_sum_tolerance)
        failed = [c for c in criteria if c.x < self.cfg.ats.pass_threshold]
        if not failed:
            advice, status = {}, "no_failed_criteria"
        elif client is None:
            advice, status = None, "invalid: no LLM client available"
        else:
            advice, status = request_advice(client, parsed.text, failed, self.cfg.llm.temperature_scoring,
                                            self.cfg.ats.advice_max_words)
        valid = advice is not None
        if advice:
            criteria = [c.model_copy(update={"llm_advice": advice.get(c.id)}) for c in criteria]
        value = cri(M, A, self.cfg.cri.gamma)
        kappa = next(c.x for c in criteria if c.id == "K1")
        matched = sorted(inputs.K_JD & inputs.K_res)
        return ATSResult(A=A, kappa=kappa, criteria=criteria, category_subtotals=self.category_subtotals(criteria),
                         llm_explanations_valid=valid, llm_advice_status=status, CRI=value,
                         readiness_label=readiness_label(value, self.cfg.cri.high_readiness_threshold),
                         keywords=KeywordSets(K_JD=sorted(inputs.K_JD), K_res=sorted(inputs.K_res), matched=matched))

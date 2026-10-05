"""Phase P3: Stage 2 matcher, WSGS, M, CRI (spec Section 7) + Section 16 hand-computed tests."""

from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from recruitbot.embeddings import CachedEmbedder, get_embedder
from recruitbot.nlp import get_nlp
from recruitbot.schemas import Bullet, JDClause, ParsedResume, ResumeUnit, Section
from recruitbot.stage1_parser.parser import ResumeParser
from recruitbot.stage2_matcher.formulas import (
    best_matches,
    clause_weight,
    cri,
    gap_order,
    has_requirement_signal,
    match_score,
    match_score_weighted,
    readiness_label,
    wsgs,
)
from recruitbot.stage2_matcher.matcher import match_resume, match_units
from recruitbot.stage2_matcher.units import MatchValidationError, _segments, jd_clauses, resume_units

A, L, B, T = 0.7, 0.1, 0.3, 0.40

# ---------------------------------------------------------------- Section 16 hand-computed values


def test_wk_no_signal():
    assert clause_weight(1, False, A, L, B) == pytest.approx(0.7, abs=1e-12)


def test_wk_with_signal():
    assert clause_weight(3, True, A, L, B) == pytest.approx(0.873111527, abs=1e-9)
    assert clause_weight(3, True, A, L, B) == pytest.approx(0.7 * math.exp(-0.2) + 0.3, abs=1e-15)


def test_wsgs_covered():
    for w in (0.0, 0.7, 0.873111527, 1.0):
        assert wsgs(w, 0.55, T) == 0.0


def test_wsgs_gap():
    assert wsgs(clause_weight(1, False, A, L, B), 0.25, T) == pytest.approx(0.105, abs=1e-12)


def test_wsgs_gap_signal():
    w3 = clause_weight(3, True, A, L, B)
    assert wsgs(w3, 0.10, T) == pytest.approx(0.2619334581, abs=1e-9)


def test_M():
    assert match_score([0.8, 0.4, 0.0]) == pytest.approx(0.4, abs=1e-12)


def test_cri_example():
    value = cri(0.6, 80, 0.55)
    assert value == pytest.approx(0.69, abs=1e-12)
    assert readiness_label(value, 0.75) == "not_high"


def test_cri_boundary_is_strict():
    assert readiness_label(0.75, 0.75) == "not_high"
    assert readiness_label(cri(0.75, 75, 0.55), 0.75) == "not_high"  # 0.7500000000000001 in floating point
    assert readiness_label(0.7501, 0.75) == "high"


def test_M_weighted():
    assert match_score_weighted([1.0, 3.0], [0.2, 0.6]) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        match_score_weighted([0.0], [0.5])


def test_match_score_empty():
    with pytest.raises(ValueError):
        match_score([])


def test_clause_weight_k_is_one_based():
    with pytest.raises(ValueError):
        clause_weight(0, False, A, L, B)


# ---------------------------------------------------------------- requirement signal


@pytest.mark.parametrize("text,expected", [
    ("You must know SQL", True), ("Python is REQUIRED", True), ("An essential skill", True),
    ("Must-have: Docker", True), ("Requirements: SQL", False), ("A musty old office", False),
    ("Essentially a data role", False), ("required.", True),
])
def test_requirement_signal(text, expected):
    assert has_requirement_signal(text, ["must", "required", "essential"]) is expected


# ---------------------------------------------------------------- similarity aggregation


def test_best_matches_clip_and_argmax():
    sim = np.array([[0.2, -0.5, 0.9], [0.6, -0.1, 0.3]])
    s_hat, arg = best_matches(sim, clip_negative=True)
    assert s_hat.tolist() == [0.6, 0.0, 0.9] and arg.tolist() == [1, 1, 0]
    s_raw, _ = best_matches(sim, clip_negative=False)
    assert s_raw.tolist() == [0.6, -0.1, 0.9]
    assert best_matches(np.array([[1.0000001]]), True)[0][0] == 1.0
    with pytest.raises(ValueError):
        best_matches(np.zeros((0, 3)), True)


def test_gap_order_desc_ties_by_k():
    assert gap_order([1, 2, 3, 4], [0.1, 0.3, 0.0, 0.3]) == [1, 3, 0]


# ---------------------------------------------------------------- properties (hypothesis)

prob = st.floats(min_value=0.0, max_value=1.0, allow_nan=False)


@given(k=st.integers(min_value=1, max_value=200), signal=st.booleans(), s=prob)
def test_wsgs_bounds(k, signal, s):
    w = clause_weight(k, signal, A, L, B)
    value = wsgs(w, s, T)
    assert 0.0 <= value <= (A + B) * T + 1e-15


@given(w=st.floats(min_value=0.0, max_value=A + B), s1=prob, s2=prob)
def test_wsgs_non_increasing_in_s_hat(w, s1, s2):
    lo, hi = sorted((s1, s2))
    assert wsgs(w, hi, T) <= wsgs(w, lo, T)


@given(st.lists(st.lists(st.floats(min_value=-1, max_value=1, allow_nan=False), min_size=3, max_size=3),
                min_size=1, max_size=6))
def test_M_in_unit_interval(rows):
    s_hat, _ = best_matches(np.array(rows), clip_negative=True)
    assert 0.0 <= match_score(s_hat.tolist()) <= 1.0


@given(m=prob, a=st.floats(min_value=0, max_value=100))
def test_cri_in_unit_interval(m, a):
    assert 0.0 <= cri(m, a, 0.55) <= 1.0 + 1e-12


# ---------------------------------------------------------------- units


def _parsed(bullets, skills_text, projects=()):
    lines = ["EXPERIENCE", *[b for b in bullets], "SKILLS", *skills_text.split("\n")]
    secs = [Section(canonical_name="experience", raw_header="EXPERIENCE", header_score=100, start_line=0,
                    end_line=len(bullets), text="\n".join(bullets)),
            Section(canonical_name="skills", raw_header="SKILLS", header_score=100, start_line=len(bullets) + 1,
                    end_line=len(lines) - 1, text=skills_text)]
    bl = [Bullet(id=f"b{i + 1}", section="experience", text=t, entry_id=None) for i, t in enumerate(bullets)]
    bl += [Bullet(id=f"p{i + 1}", section="projects", text=t, entry_id=None) for i, t in enumerate(projects)]
    return ParsedResume(doc_id="x", file_type="pdf", page_count=1, page_count_estimated=False,
                        extracted_char_count=500, word_count=100, file_format_valid=True, lines=lines,
                        text="\n".join(lines), sections=secs, entities=[], bullets=bl, experience_entries=[],
                        contact={}, fonts=[], warnings=[])


def test_resume_units_experience_and_skills_split(cfg):
    items = ", ".join(f"skill{i}" for i in range(1, 14))  # 13 items > 12 -> chunks of 6, 6, 1
    parsed = _parsed(["Built a thing", "Led a team"], f"Python, SQL\n• {items}\n\n", projects=["Proj bullet"])
    units = resume_units(parsed, cfg)
    assert [(u.id, u.kind) for u in units] == [("b1", "experience_bullet"), ("b2", "experience_bullet"),
                                               ("s1", "skills_line"), ("s2", "skills_line"), ("s3", "skills_line"),
                                               ("s4", "skills_line")]
    assert units[2].text == "Python, SQL"
    assert units[3].text == "skill1, skill2, skill3, skill4, skill5, skill6"
    assert units[5].text == "skill13"


def test_resume_units_exactly_12_items_not_split(cfg):
    items = ", ".join(f"k{i}" for i in range(12))
    assert len(resume_units(_parsed([], items), cfg)) == 1


def test_resume_units_include_projects(cfg):
    from recruitbot.config import load_config

    over = load_config(overrides={"matcher": {"include_projects": True}})
    units = resume_units(_parsed(["Built"], "", projects=["Proj bullet"]), over)
    assert [u.kind for u in units] == ["experience_bullet", "project_bullet"]


# ---------------------------------------------------------------- JD clauses (real spaCy segmentation)


JD = """Senior Data Engineer
About us
We are a leading fintech company headquartered in Bengaluru.
Responsibilities:
• Design and build batch and streaming data pipelines on AWS.
• Own data quality checks for critical tables.
- Mentor two junior engineers.
Requirements
You must have 4+ years of experience with Python and SQL. Experience with Airflow is required.
Kafka knowledge is essential for this role.
Nice to have: dbt
We offer health insurance and stock options.
How to apply: send your resume to jobs@example.com.
We are an equal opportunity employer.
"""


@pytest.fixture(scope="module")
def nlp(cfg):
    return get_nlp(cfg)


def test_jd_segments_bullets_and_headings():
    segs = _segments("Title Line\n• one two three four\nA paragraph line that is long enough.\ncontinues here.\n\nX", 6)
    assert segs == [("Title Line", False), ("one two three four", True),
                    ("A paragraph line that is long enough. continues here.", False), ("X", False)]


@pytest.mark.models
def test_jd_clauses_split_filter_and_weights(nlp, cfg):
    clauses = jd_clauses(JD, nlp, cfg)
    texts = [c.text for c in clauses]
    assert texts == [
        "Design and build batch and streaming data pipelines on AWS.",
        "Own data quality checks for critical tables.",
        "Mentor two junior engineers.",
        "You must have 4+ years of experience with Python and SQL.",
        "Experience with Airflow is required.",
        "Kafka knowledge is essential for this role.",
        "Nice to have: dbt",  # 4 word tokens >= min_clause_tokens, so it is kept
    ]
    assert [c.index_k for c in clauses] == [1, 2, 3, 4, 5, 6, 7]
    assert [c.is_requirement_signal for c in clauses] == [False, False, False, True, True, True, False]
    for c in clauses:
        expected = 0.7 * math.exp(-0.1 * (c.index_k - 1)) + (0.3 if c.is_requirement_signal else 0.0)
        assert c.weight_w_k == pytest.approx(expected, abs=1e-15)


@pytest.mark.models
def test_jd_with_no_clauses_raises(nlp, cfg):
    with pytest.raises(MatchValidationError):
        jd_clauses("Data Engineer\nApply now\n\nWe offer great perks.", nlp, cfg)


# ---------------------------------------------------------------- matcher with a synthetic stub embedder


class SyntheticTableEmbedder:
    """Test-only: returns fixed unit vectors per text."""

    model_name = "synthetic-table"

    def __init__(self, table):
        self.table = {k: np.asarray(v, dtype=np.float32) / np.linalg.norm(v) for k, v in table.items()}
        self.calls = 0

    def encode(self, texts):
        self.calls += 1
        return np.stack([self.table[t] for t in texts]) if texts else np.zeros((0, 2), dtype=np.float32)


def _clauses(*texts_signals):
    out = []
    for k, (text, sig) in enumerate(texts_signals, start=1):
        out.append(JDClause(index_k=k, text=text, is_requirement_signal=sig,
                            weight_w_k=clause_weight(k, sig, A, L, B)))
    return out


def test_match_units_gap_list(cfg):
    # unit vectors at chosen angles give exact cosines
    def vec(theta):
        return [math.cos(theta), math.sin(theta)]

    table = {"u1": vec(0.0), "u2": vec(math.pi / 2), "c1": vec(0.0), "c2": vec(math.acos(0.25)),
             "c3": vec(math.pi / 2 + math.acos(0.10)), "c4": vec(math.pi)}
    emb = SyntheticTableEmbedder(table)
    units = [ResumeUnit(id="b1", kind="experience_bullet", text="u1"),
             ResumeUnit(id="s1", kind="skills_line", text="u2")]
    clauses = _clauses(("c1", False), ("c2", False), ("c3", True), ("c4", False))
    res, internals = match_units(units, clauses, emb, cfg)
    assert res.s_hat == pytest.approx([1.0, max(0.25, math.sin(math.acos(0.25))), math.cos(math.acos(0.10)), 0.0])
    # c4 is opposite to u1 and orthogonal to u2 -> best cosine 0 (u2), clipped at 0 anyway
    w = [c.weight_w_k for c in clauses]
    expected_wsgs = [wsgs(wk, s, T) for wk, s in zip(w, res.s_hat)]
    assert res.wsgs == pytest.approx(expected_wsgs)
    assert [g.index_k for g in res.gap_list] == [k for k in sorted(
        [c.index_k for c, v in zip(clauses, expected_wsgs) if v > 0], key=lambda k: (-expected_wsgs[k - 1], k))]
    assert res.M == pytest.approx(sum(res.s_hat) / 4)
    assert internals.M_weighted == pytest.approx(sum(a * b for a, b in zip(w, res.s_hat)) / sum(w))
    g = res.gap_list[0]
    assert g.best_resume_text in ("u1", "u2") and g.w_k == pytest.approx(w[g.index_k - 1])


def test_match_units_requires_units_and_clauses(cfg):
    emb = SyntheticTableEmbedder({"a": [1, 0]})
    with pytest.raises(MatchValidationError):
        match_units([], _clauses(("a", False)), emb, cfg)
    with pytest.raises(MatchValidationError):
        match_units([ResumeUnit(id="b1", kind="experience_bullet", text="a")], [], emb, cfg)


def test_cached_embedder_reuses_vectors():
    inner = SyntheticTableEmbedder({"a": [1, 0], "b": [0, 1]})
    cached = CachedEmbedder(inner)
    first = cached.encode(["a", "b", "a"])
    second = cached.encode(["b", "a"])
    assert inner.calls == 1 and len(cached) == 2
    assert np.array_equal(first[0], second[1])
    assert cached.encode([]).shape[0] == 0


# ---------------------------------------------------------------- real embedding model


@pytest.fixture(scope="module")
def embedder(cfg):
    return get_embedder(cfg.matcher.embedding_model, cfg.matcher.embedding_batch_size)


@pytest.mark.models
def test_encoding_is_deterministic_and_normalized(embedder):
    texts = ["Built ETL pipelines in Python", "Experience with Kafka is essential", "Led a team of 4"]
    a = embedder.encode(texts)
    b = embedder.encode(texts)
    assert a.shape == (3, 768)
    assert np.array_equal(a, b)
    assert np.allclose(np.linalg.norm(a, axis=1), 1.0, atol=1e-5)


@pytest.mark.models
def test_match_resume_end_to_end_deterministic(cfg, nlp, embedder, fixtures_dir):
    parser = ResumeParser(cfg, nlp)
    parsed = parser.parse((fixtures_dir / "synthetic_resume_01.pdf").read_bytes(), "synthetic_resume_01.pdf")
    clauses = jd_clauses(JD, nlp, cfg)
    r1, i1 = match_resume(parsed, clauses, embedder, cfg)
    r2, i2 = match_resume(parsed, clauses, CachedEmbedder(embedder), cfg)
    assert r1.model_dump() == r2.model_dump() and i1.M_weighted == i2.M_weighted
    assert 0.0 <= r1.M <= 1.0 and len(r1.s_hat) == len(clauses)
    assert {u.kind for u in r1.resume_units} == {"experience_bullet", "skills_line"}
    assert all(r1.gap_list[i].wsgs >= r1.gap_list[i + 1].wsgs for i in range(len(r1.gap_list) - 1))
    for g in r1.gap_list:
        assert g.wsgs > 0 and g.s_hat < cfg.matcher.tau


@settings(deadline=None, max_examples=25)
@given(s=st.lists(prob, min_size=1, max_size=10))
def test_gap_list_sorted_property(cfg, s):
    clauses = _clauses(*[(f"c{i}", i % 2 == 0) for i in range(len(s))])
    vals = [wsgs(c.weight_w_k, v, T) for c, v in zip(clauses, s)]
    order = gap_order([c.index_k for c in clauses], vals)
    assert all(vals[order[i]] >= vals[order[i + 1]] for i in range(len(order) - 1))
    assert all(vals[i] > 0 for i in order) and len(order) == sum(v > 0 for v in vals)

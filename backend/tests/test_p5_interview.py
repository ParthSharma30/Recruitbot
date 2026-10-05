"""Phase P5: Stage 4 adaptive interview — Algorithm 1 with guards, pools, ConversationChain memory, FAISS."""

from __future__ import annotations

import json

import numpy as np
import pytest
import spacy

from recruitbot.config import load_config
from recruitbot.lexicons import load_jsonl, load_lines, load_yaml
from recruitbot.llm.client import LLMClient
from recruitbot.llm.prompts import PromptRegistry
from recruitbot.nlp import skill_patterns
from recruitbot.schemas import Bullet, ExperienceEntry, JDClause, ParsedResume, Question, Section, Turn
from recruitbot.stage2_matcher.formulas import clause_weight
from recruitbot.stage4_interview.answer_wsgs import compute_answer_wsgs
from recruitbot.stage4_interview.conversation import build_memory, run_conversation_turn
from recruitbot.stage4_interview.engine import (
    InterviewEngine,
    InterviewError,
    InterviewState,
    condition_is_adaptive,
)
from recruitbot.stage4_interview.pools import (
    PoolBuilder,
    jd_skills,
    resume_summary,
    validate_action,
    validate_question_text,
)
from recruitbot.stage4_interview.retrieval import BulletIndex
from synthetic_helpers import SyntheticRoutingProvider, SyntheticScriptedProvider

# ---------------------------------------------------------------- test-only stubs


class SyntheticKeywordEmbedder:
    """Test-only embedding stub: texts containing 'BAD' are orthogonal to everything else; all other texts share
    one direction unless an explicit vector is registered."""

    model_name = "synthetic-keyword"

    def __init__(self, overrides=None):
        self.overrides = overrides or {}

    def encode(self, texts):
        out = []
        for t in texts:
            if t in self.overrides:
                v = np.asarray(self.overrides[t], dtype=np.float32)
            elif "BAD" in t:
                v = np.array([0.0, 1.0, 0.0], dtype=np.float32)
            else:
                v = np.array([1.0, 0.0, 0.0], dtype=np.float32)
            out.append(v / np.linalg.norm(v))
        return np.stack(out) if out else np.zeros((0, 3), dtype=np.float32)


@pytest.fixture(scope="module")
def sent_nlp():
    nlp = spacy.blank("en")
    nlp.add_pipe("sentencizer")
    return nlp


def _clauses(n=6):
    out = []
    for k in range(1, n + 1):
        sig = k == 3
        out.append(JDClause(index_k=k, text=f"clause {k} about kafka", is_requirement_signal=sig,
                            weight_w_k=clause_weight(k, sig, 0.7, 0.1, 0.3)))
    return out


def _parsed():
    lines = ["EXPERIENCE", "Engineer | Acme | Jan 2020", "• Built Kafka pipelines", "• Led 3 engineers"]
    return ParsedResume(
        doc_id="d", file_type="pdf", page_count=1, page_count_estimated=False, extracted_char_count=300,
        word_count=60, file_format_valid=True, lines=lines, text="\n".join(lines),
        sections=[Section(canonical_name="experience", raw_header="EXPERIENCE", header_score=100, start_line=0,
                          end_line=3, text="\n".join(lines[1:]))],
        entities=[], bullets=[Bullet(id="b1", section="experience", text="Built Kafka pipelines", entry_id="e1"),
                              Bullet(id="b2", section="experience", text="Led 3 engineers", entry_id="e1")],
        experience_entries=[ExperienceEntry(id="e1", title="Engineer", company="Acme", dates=["Jan 2020"],
                                            bullet_ids=["b1", "b2"], header_line=1)],
        contact={"email": "a@example.com"}, fonts=["Arial"], warnings=[])


def _pools(t=3, b=3, s=3):
    def qs(pool, prefix, n):
        return [Question(id=f"{prefix}{i}", pool=pool, text=f"{pool} question {i}?", target_clause_ids=[1, 3])
                for i in range(1, n + 1)]

    return {"technical": qs("technical", "t", t), "behavioral": qs("behavioral", "b", b),
            "situational": qs("situational", "s", s)}


FOLLOWUP_TEXT = "Can you walk me through how you handled that requirement?"


def _engine(cfg, sent_nlp, registry, call_logger, provider=None, embedder=None):
    prov = provider or SyntheticRoutingProvider([("Interviewer:", FOLLOWUP_TEXT)])
    client = LLMClient(prov, registry, call_logger, retry_attempts=2)
    return InterviewEngine(cfg, sent_nlp, embedder or SyntheticKeywordEmbedder(), client, registry, _parsed(),
                           _clauses()), prov


@pytest.fixture
def registry(cfg):
    return PromptRegistry(cfg.path(cfg.llm.prompts_dir))


GOOD = "I designed the Kafka pipeline end to end. It handled all our events."
BAD = "BAD I am not sure about that."

# ---------------------------------------------------------------- Algorithm 1 acceptance (spec 9.4)


def test_high_wsgs_answer_triggers_exactly_one_followup(cfg, sent_nlp, registry, call_logger):
    eng, prov = _engine(cfg, sent_nlp, registry, call_logger)
    st = InterviewState.new(_pools(), adaptive=True)
    q1 = eng.start(st)
    assert q1.id == "t1"
    turn = eng.answer(st, "t1", BAD)
    assert turn.answer_wsgs_max > cfg.interview.delta and turn.followup_triggered
    assert turn.gap_clause_k == 3  # targets [1, 3]: WSGS_1 = 0.7*0.4 = 0.28 < WSGS_3 = 0.873*0.4 = 0.349
    fq = st.current_question
    assert fq.pool == "followup" and fq.parent_question_id == "t1" and fq.text == FOLLOWUP_TEXT
    assert st.main_asked == 0 and st.followups_for == {"t1": 1}


def test_second_high_wsgs_answer_does_not_trigger_another_followup(cfg, sent_nlp, registry, call_logger):
    eng, _ = _engine(cfg, sent_nlp, registry, call_logger)
    st = InterviewState.new(_pools(), adaptive=True)
    eng.start(st)
    eng.answer(st, "t1", BAD)
    fid = st.current_question.id
    turn2 = eng.answer(st, fid, BAD)
    assert turn2.answer_wsgs_max > cfg.interview.delta and not turn2.followup_triggered
    assert st.current_question.id == "b1" and st.main_asked == 1 and st.followups_for == {"t1": 1}


def test_low_wsgs_answer_moves_on(cfg, sent_nlp, registry, call_logger):
    eng, prov = _engine(cfg, sent_nlp, registry, call_logger)
    st = InterviewState.new(_pools(), adaptive=True)
    eng.start(st)
    turn = eng.answer(st, "t1", GOOD)
    assert turn.answer_wsgs_max == 0.0 and not turn.followup_triggered and turn.gap_clause_k is None
    assert st.current_question.id == "b1" and prov.prompts == []


def test_pool_rotation_order_T_B_S(cfg, sent_nlp, registry, call_logger):
    eng, _ = _engine(cfg, sent_nlp, registry, call_logger)
    st = InterviewState.new(_pools(), adaptive=True)
    order = [eng.start(st).pool]
    while not st.terminated:
        eng.answer(st, st.current_question.id, GOOD)
        if st.current_question:
            order.append(st.current_question.pool)
    assert order == ["technical", "behavioral", "situational"] * 2 + ["technical", "behavioral"]


def test_session_terminates_after_8_main_questions(cfg, sent_nlp, registry, call_logger):
    eng, _ = _engine(cfg, sent_nlp, registry, call_logger)
    st = InterviewState.new(_pools(), adaptive=True)
    eng.start(st)
    answers = 0
    while not st.terminated:
        eng.answer(st, st.current_question.id, BAD if answers % 3 == 0 else GOOD)
        answers += 1
    assert st.main_asked == 8 and st.termination_reason == "max_main_questions"
    mains = [t for t in st.turns if t.question.pool != "followup"]
    assert len(mains) == 8 and st.current_question is None
    with pytest.raises(InterviewError):
        eng.answer(st, "t1", GOOD)


def test_skip_empty_pool_and_exhaustion(cfg, sent_nlp, registry, call_logger):
    eng, _ = _engine(cfg, sent_nlp, registry, call_logger)
    st = InterviewState.new(_pools(t=2, b=0, s=1), adaptive=True)
    seen = [eng.start(st).id]
    while not st.terminated:
        eng.answer(st, st.current_question.id, GOOD)
        if st.current_question:
            seen.append(st.current_question.id)
    assert seen == ["t1", "s1", "t2"] and st.termination_reason == "pools_exhausted" and st.main_asked == 3


def test_empty_pools_terminate_at_start(cfg, sent_nlp, registry, call_logger):
    eng, _ = _engine(cfg, sent_nlp, registry, call_logger)
    st = InterviewState.new(_pools(0, 0, 0), adaptive=True)
    assert eng.start(st) is None and st.terminated and st.termination_reason == "pools_exhausted"


def test_empty_answer_never_triggers_followup(cfg, sent_nlp, registry, call_logger):
    eng, prov = _engine(cfg, sent_nlp, registry, call_logger)
    st = InterviewState.new(_pools(), adaptive=True)
    eng.start(st)
    turn = eng.answer(st, "t1", "   ")
    assert turn.answer_empty and turn.answer_wsgs_max is None and not turn.followup_triggered
    assert st.current_question.id == "b1" and prov.prompts == []


def test_control_condition_is_non_adaptive(cfg, sent_nlp, registry, call_logger):
    assert condition_is_adaptive("treatment") and condition_is_adaptive(None) and not condition_is_adaptive("control")
    eng, prov = _engine(cfg, sent_nlp, registry, call_logger)
    st = InterviewState.new(_pools(), adaptive=False)
    eng.start(st)
    turn = eng.answer(st, "t1", BAD)
    assert not turn.followup_triggered and st.current_question.id == "b1" and prov.prompts == []


def test_wrong_question_id_and_double_start(cfg, sent_nlp, registry, call_logger):
    eng, _ = _engine(cfg, sent_nlp, registry, call_logger)
    st = InterviewState.new(_pools(), adaptive=True)
    with pytest.raises(InterviewError):
        eng.answer(st, "t1", GOOD)
    eng.start(st)
    with pytest.raises(InterviewError):
        eng.start(st)
    with pytest.raises(InterviewError):
        eng.answer(st, "b1", GOOD)


def test_user_can_end_any_time(cfg, sent_nlp, registry, call_logger):
    eng, _ = _engine(cfg, sent_nlp, registry, call_logger)
    st = InterviewState.new(_pools(), adaptive=True)
    eng.start(st)
    eng.end(st)
    assert st.terminated and st.termination_reason == "ended_by_user" and st.current_question is None


def test_failed_followup_generation_is_not_invented(cfg, sent_nlp, registry, call_logger):
    prov = SyntheticScriptedProvider(["no question mark here", "two? questions?", "also bad"])
    eng, _ = _engine(cfg, sent_nlp, registry, call_logger, provider=prov)
    st = InterviewState.new(_pools(), adaptive=True)
    eng.start(st)
    turn = eng.answer(st, "t1", BAD)
    assert not turn.followup_triggered and turn.followup_error.startswith("invalid after 3 attempts")
    assert st.current_question.id == "b1" and st.main_asked == 1
    assert len(prov.prompts) == 3 and "INVALID" not in prov.prompts[0]
    assert "must end with a question mark" in prov.prompts[1]


def test_followup_prompt_uses_memory_gap_clause_and_faiss_bullets(cfg, sent_nlp, registry, call_logger):
    eng, prov = _engine(cfg, sent_nlp, registry, call_logger)
    st = InterviewState.new(_pools(), adaptive=True)
    eng.start(st)
    eng.answer(st, "t1", BAD)
    prompt = prov.prompts[0]
    assert "You are a hiring manager" in prompt  # InitPrompt(R, J, "hiring manager")
    assert "AI: technical question 1?" in prompt and f"Human: {BAD}" in prompt  # memory B
    assert '"clause 3 about kafka"' in prompt  # argmax_k WSGS_k
    assert "- Built Kafka pipelines" in prompt and "- Led 3 engineers" in prompt  # FAISS top bullets
    entry = call_logger.read()[0]
    assert entry["prompt_id"] == "q_followup" and entry["purpose"] == "followup" and entry["params"] == {
        "temperature": 0.7}


def test_memory_window_keeps_last_8_pairs():
    q = [Question(id=f"q{i}", pool="technical", text=f"Question {i}?", target_clause_ids=[]) for i in range(10)]
    turns = [Turn(question=q[i], answer=f"Answer {i}.", answer_id=f"a{i}", answer_wsgs_max=0.0, answer_empty=False,
                  followup_triggered=False, timestamp="t") for i in range(10)]
    history = build_memory(turns, 8).load_memory_variables({})["history"]
    assert "Question 2?" in history and "Answer 9." in history
    assert "Question 1?" not in history and "Answer 0." not in history
    assert history.count("AI: ") == 8 and history.count("Human: ") == 8


def test_run_conversation_turn_validates(cfg, registry, call_logger):
    prov = SyntheticRoutingProvider([("Interviewer:", "What next?")])
    client = LLMClient(prov, registry, call_logger, retry_attempts=0)
    out = run_conversation_turn(client, registry, "SYSTEM {braces ok}", [], 8, "INSTR", "q_followup", 0.7, None)
    assert out == "What next?"
    assert prov.prompts[0].startswith("SYSTEM {braces ok}") and "INSTR" in prov.prompts[0]

    def reject(text):
        raise ValueError("nope")

    with pytest.raises(ValueError):
        run_conversation_turn(client, registry, "S", [], 8, "I", "q_followup", 0.7, reject)


# ---------------------------------------------------------------- ComputeWSGS with original global weights


def test_answer_wsgs_uses_global_weights(cfg, sent_nlp):
    clauses = _clauses()
    targets = [clauses[2]]  # k = 3 with requirement signal: w = 0.873111527
    gaps = compute_answer_wsgs("BAD first. BAD second.", targets, sent_nlp, SyntheticKeywordEmbedder(), 0.40, True)
    assert gaps.sentences == ["BAD first.", "BAD second."]
    assert gaps.wsgs == pytest.approx([0.873111527 * 0.40], abs=1e-9) and gaps.argmax_k == 3
    none = compute_answer_wsgs("anything", [], sent_nlp, SyntheticKeywordEmbedder(), 0.40, True)
    assert none.max_wsgs == 0.0 and none.argmax_k is None


# ---------------------------------------------------------------- FAISS


def test_bullet_index_top_k():
    emb = SyntheticKeywordEmbedder({"kafka": [1, 0, 0], "spark": [0.9, 0.1, 0], "cooking": [0, 0, 1],
                                    "query": [1, 0, 0]})
    idx = BulletIndex(["cooking", "spark", "kafka"], emb)
    top = idx.top_k("query", 2)
    assert [b for b, _ in top] == ["kafka", "spark"] and top[0][1] == pytest.approx(1.0, abs=1e-6)
    assert BulletIndex([], emb).top_k("query", 3) == []
    assert len(idx.top_k("query", 10)) == 3


# ---------------------------------------------------------------- pools


def test_validators():
    assert validate_question_text('  "How would you scale Kafka?" ', 60) == "How would you scale Kafka?"
    for bad, msg in [("", "empty"), ("No question", "question mark"), ("A? B?", "exactly one"),
                     ("Line one\nline two?", "single line"), (" ".join(["w"] * 61) + "?", "61 words")]:
        with pytest.raises(ValueError, match=msg):
            validate_question_text(bad, 60)
    assert validate_action("Reduced API latency with caching.") == "reduced API latency with caching"
    for bad in ["", "what?", "Tell me about a time", " ".join(["w"] * 21)]:
        with pytest.raises(ValueError):
            validate_action(bad)


def test_behavioral_bank_has_30_star_prompts(cfg):
    bank = load_yaml(str(cfg.path(cfg.interview.behavioral_bank)))["questions"]
    assert len(bank) >= 30 and len(set(bank)) == len(bank)
    assert all("situation" in q and "result" in q for q in bank)


@pytest.fixture(scope="module")
def ruler_nlp(cfg):
    nlp = spacy.blank("en")
    ruler = nlp.add_pipe("entity_ruler")
    ruler.add_patterns(skill_patterns(nlp, load_lines(str(cfg.path(cfg.parser.skills_lexicon))))
                       + [dict(r) for r in load_jsonl(str(cfg.path(cfg.parser.degree_patterns)))])
    return nlp


def test_jd_skills_order_and_dedupe(ruler_nlp):
    assert jd_skills("Python and SQL. Also python, Kafka, sql and Docker.", ruler_nlp) == [
        "Python", "SQL", "Kafka", "Docker"]


def _pool_provider(dup_situational=False):
    counter = {"t": 0, "s": 0}

    def technical(prompt):
        counter["t"] += 1
        return json.dumps({"question": f"How have you used tool number {counter['t']} in production?"})

    def behavioral(prompt):
        return "<scratchpad>pick one</scratchpad>" + json.dumps({"action": "Built Kafka pipelines for events."})

    def situational(prompt):
        counter["s"] += 1
        text = "What would you do if the pipeline failed?" if dup_situational else \
            f"What would you do in dilemma {counter['s']}?"
        return json.dumps({"question": text})

    return SyntheticRoutingProvider([("technical interview question", technical),
                                     ("behavioral (STAR)", behavioral), ("situational interview", situational)])


def test_pool_builder_shapes_targets_and_bank_fill(cfg, ruler_nlp, registry, call_logger):
    small = load_config(overrides={"interview": {"pool_sizes": {"technical_max": 2}}})
    prov = _pool_provider()
    client = LLMClient(prov, registry, call_logger, retry_attempts=2)
    clauses = [JDClause(index_k=1, text="Build pipelines with Kafka.", is_requirement_signal=False, weight_w_k=0.7),
               JDClause(index_k=2, text="Python is required.", is_requirement_signal=True, weight_w_k=0.93),
               JDClause(index_k=3, text="Strong SQL for reporting.", is_requirement_signal=False, weight_w_k=0.57)]
    # make every question text distinct in embedding space so nothing is deduplicated
    res = PoolBuilder(small, ruler_nlp, _DistinctEmbedder(), client, registry).build(
        _parsed(), clauses, "Kafka, Python, SQL and Docker needed.")
    t, b, s = res.pools["technical"], res.pools["behavioral"], res.pools["situational"]
    assert len(t) == 2 and [q.target_clause_ids for q in t] == [[1], [2]]  # clauses containing the skill
    assert b[0].text == ("Tell me about a time when you built Kafka pipelines for events. Describe the situation, "
                         "your task, the actions you took, and the result.")
    assert len(b) == 2 and any(e["event"] == "filled_from_behavioral_bank" for e in res.events)  # 1 entry < min 2
    assert len(s) == 3
    for q in t:
        assert q.text.endswith("?") and len(q.target_clause_ids) == 1
    for q in s:
        assert q.text.endswith("?") and len(q.target_clause_ids) == 2
    for q in b:
        assert q.text.endswith("and the result.") and len(q.target_clause_ids) == 2
    ids = [q.id for q in t + b + s]
    assert ids == [f"q{i}" for i in range(1, len(ids) + 1)]
    assert {x["params"]["temperature"] for x in call_logger.read()} == {0.7}


class _DistinctEmbedder:
    """Test-only: a different random unit vector per distinct text (seeded), so nothing is a duplicate."""

    model_name = "synthetic-distinct"

    def __init__(self):
        self.rng = np.random.default_rng(0)
        self.cache = {}

    def encode(self, texts):
        out = []
        for t in texts:
            if t not in self.cache:
                v = self.rng.normal(size=64)
                self.cache[t] = (v / np.linalg.norm(v)).astype(np.float32)
            out.append(self.cache[t])
        return np.stack(out) if out else np.zeros((0, 64), dtype=np.float32)


def test_pool_builder_dedupes_and_drops(cfg, ruler_nlp, registry, call_logger):
    small = load_config(overrides={"interview": {"pool_sizes": {"technical_max": 0, "behavioral_max": 0,
                                                                "behavioral_min": 0, "situational": 2}}})
    client = LLMClient(_pool_provider(dup_situational=True), registry, call_logger, retry_attempts=2)
    clauses = _clauses(2)
    res = PoolBuilder(small, ruler_nlp, _DistinctEmbedder(), client, registry).build(_parsed(), clauses, "Kafka.")
    assert len(res.pools["situational"]) == 1
    kinds = [e["event"] for e in res.events]
    assert kinds == ["regenerated_duplicate", "dropped_duplicate"]


def test_pool_builder_drops_on_llm_failure(cfg, ruler_nlp, registry, call_logger):
    small = load_config(overrides={"interview": {"pool_sizes": {"technical_max": 1, "behavioral_max": 0,
                                                                "behavioral_min": 0, "situational": 0}}})
    client = LLMClient(SyntheticScriptedProvider(["bad", "bad", "bad"]), registry, call_logger, retry_attempts=2)
    res = PoolBuilder(small, ruler_nlp, _DistinctEmbedder(), client, registry).build(_parsed(), _clauses(2), "Kafka.")
    assert res.pools["technical"] == [] and res.events[0]["event"] == "dropped_llm_failure"


def test_resume_summary_is_factual():
    text = resume_summary(_parsed())
    assert "Engineer at Acme (Jan 2020)" in text and "- Built Kafka pipelines" in text


# ---------------------------------------------------------------- real session against Ollama


@pytest.mark.ollama
@pytest.mark.models
def test_real_session_against_ollama_with_scripted_answers(fixtures_dir, call_logger):
    """Reduced pool sizes and session length keep this integration test to a few minutes on this machine;
    every component (pools, ComputeWSGS, ConversationChain follow-ups, FAISS) is the production code."""
    from test_p3_matcher import JD

    from recruitbot.embeddings import CachedEmbedder, get_embedder
    from recruitbot.llm.factory import build_provider
    from recruitbot.nlp import get_nlp
    from recruitbot.stage1_parser.parser import ResumeParser
    from recruitbot.stage2_matcher.units import jd_clauses

    cfg = load_config(overrides={"interview": {"main_questions_per_session": 3,
                                               "pool_sizes": {"technical_max": 1, "behavioral_max": 1,
                                                              "behavioral_min": 1, "situational": 1}}})
    nlp = get_nlp(cfg)
    emb = CachedEmbedder(get_embedder(cfg.matcher.embedding_model))
    reg = PromptRegistry(cfg.path(cfg.llm.prompts_dir))
    client = LLMClient(build_provider(cfg, False), reg, call_logger, cfg.llm.json_retry_attempts,
                       context={"session_id": "integration"})
    parsed = ResumeParser(cfg, nlp).parse((fixtures_dir / "synthetic_resume_01.pdf").read_bytes(), "r.pdf")
    clauses = jd_clauses(JD, nlp, cfg)
    built = PoolBuilder(cfg, nlp, emb, client, reg).build(parsed, clauses, JD)
    assert sum(len(v) for v in built.pools.values()) >= 1
    state = InterviewState.new(built.pools, adaptive=True, events=built.events)
    eng = InterviewEngine(cfg, nlp, emb, client, reg, parsed, clauses)
    q = eng.start(state)
    scripted = ["I like computers.",  # deliberately off-target: should leave gaps
                "At Infosys I built Python microservices on AWS that processed 2 million records per day, and I "
                "added data quality checks before loading the tables.",
                "I would first check the failing pipeline's logs, then roll back the last change and tell the team.",
                "I mentored two junior engineers through code reviews every week."]
    i = 0
    while not state.terminated and i < 10:
        turn = eng.answer(state, q.id, scripted[min(i, len(scripted) - 1)])
        if turn.answer_wsgs_max is not None and turn.answer_wsgs_max > cfg.interview.delta \
                and state.followups_for.get(turn.question.parent_question_id or turn.question.id, 0) <= 1 \
                and turn.question.pool != "followup":
            assert turn.followup_triggered or turn.followup_error
        q = state.current_question
        i += 1
    assert state.terminated and state.termination_reason in ("max_main_questions", "pools_exhausted")
    mains = [t for t in state.turns if t.question.pool != "followup"]
    assert len(mains) <= 3
    for t in state.turns:
        assert t.question.text.strip()
    for t in [t for t in state.turns if t.question.pool == "followup"]:
        assert t.question.text.endswith("?") and t.question.parent_question_id
    log = call_logger.read()
    assert log and all(e["session_id"] == "integration" for e in log)
    assert {e["prompt_id"] for e in log} <= {"q_technical", "q_behavioral", "q_situational", "q_followup"}

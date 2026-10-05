"""Phase P6: Stage 5 feedback engine (spec Section 10) + Section 16 hand-computed tests."""

from __future__ import annotations

import json

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from recruitbot.lexicons import load_lines
from recruitbot.llm.client import LLMClient
from recruitbot.llm.prompts import PromptRegistry
from recruitbot.schemas import JDClause, Question, StarSpans
from recruitbot.stage5_feedback import dimensions as D
from recruitbot.stage5_feedback.engine import FeedbackEngine
from recruitbot.stage5_feedback.explain import explain, numbers_in, validate_explanation
from recruitbot.stage5_feedback.lexicon_match import PhraseCounter, lex_tokens
from recruitbot.stage5_feedback.star import StarOutput, extract_star, verbatim_filter
from synthetic_helpers import SyntheticRoutingProvider, SyntheticScriptedProvider

PHI = {"situation": 0.15, "task": 0.20, "action": 0.40, "result": 0.25}

# ---------------------------------------------------------------- Section 16


def test_scs_situation_and_action():
    value = D.scs(StarSpans(situation="We had an outage.", action="I rolled back."), PHI)
    assert value == pytest.approx(0.55, abs=1e-12)
    assert D.d_str(value) == pytest.approx(5.5, abs=1e-12)


def test_scs_all_and_none():
    assert D.scs(StarSpans(situation="a", task="b", action="c", result="d"), PHI) == pytest.approx(1.0)
    assert D.scs(StarSpans(), PHI) == 0.0
    assert D.scs(StarSpans(result="   "), PHI) == 0.0


def test_d_spc_one_metric():
    assert D.d_spc(1, 3) == pytest.approx(3.3333, abs=1e-4)
    assert D.d_spc(5, 3) == 10.0 and D.d_spc(0, 3) == 0.0


def test_d_con_two_hedges_one_filler_50_tokens():
    assert D.d_con(2, 1, 50) == pytest.approx(9.4, abs=1e-12)
    assert D.d_con(0, 0, 0) == 1.0


def test_d_rel_clip():
    raw = D.d_rel(0.05)
    assert raw == pytest.approx(0.5) and D.clip(raw, 1, 10) == 1.0
    assert D.clip(D.d_rel(-0.3), 1, 10) == 1.0 and D.clip(D.d_rel(1.0), 1, 10) == 10.0


def test_d_comp():
    assert D.d_comp(5.5, 6.0, 3.3333, 9.4) == pytest.approx(6.0583, abs=1e-4)


def test_hedge_overlap_longest_first(cfg):
    counter = PhraseCounter({"hedge": list(load_lines(str(cfg.path(cfg.feedback.hedges_lexicon)))),
                             "filler": list(load_lines(str(cfg.path(cfg.feedback.fillers_lexicon))))})
    assert counter.count("i'm not sure, maybe") == {"hedge": 2}
    assert counter.count("I’m not sure") == {"hedge": 1}  # curly apostrophe
    assert counter.count("Um, you know, I think it kind of worked, or something.") == {"filler": 3, "hedge": 2}
    assert counter.count("I maybelline the mayor") == {}  # whole words only
    assert counter.count("") == {}


# ---------------------------------------------------------------- lexicons


def test_hedge_lexicon_exactly_47_and_disjoint_from_fillers(cfg):
    hedges = load_lines(str(cfg.path(cfg.feedback.hedges_lexicon)))
    fillers = load_lines(str(cfg.path(cfg.feedback.fillers_lexicon)))
    assert len(hedges) == 47 and len(set(hedges)) == 47
    assert set(hedges).isdisjoint(fillers)
    assert {tuple(lex_tokens(h)) for h in hedges}.isdisjoint({tuple(lex_tokens(f)) for f in fillers})
    assert len(fillers) == 14
    assert hedges[0] == "maybe" and hedges[-1] == "conceivably" and "i'm not sure" in hedges


def test_phrase_counter_rejects_cross_category_duplicates():
    with pytest.raises(ValueError):
        PhraseCounter({"hedge": ["you know"], "filler": ["you know"]})


# ---------------------------------------------------------------- STAR verbatim validation


ANSWER = ("Our checkout service   was timing out during a sale. I had to fix it within a day. "
          "I added a Redis cache and load-tested it. Latency dropped by 40%.")


def test_verbatim_spans_kept_and_non_verbatim_rejected():
    out = StarOutput(situation="Our checkout service was timing out during a sale.",  # whitespace differs: ok
                     task="I needed to repair it quickly.",  # paraphrase: rejected
                     action="I added a Redis cache and load-tested it.", result="")
    spans, flags = verbatim_filter(out, ANSWER)
    assert spans.situation == "Our checkout service was timing out during a sale."
    assert spans.task == "" and flags["task"] == "non_verbatim_rejected"
    assert flags == {"situation": "verbatim", "task": "non_verbatim_rejected", "action": "verbatim",
                     "result": "empty"}
    assert D.scs(spans, PHI) == pytest.approx(0.55)


def test_extract_star_with_scripted_llm(cfg, call_logger):
    reg = PromptRegistry(cfg.path(cfg.llm.prompts_dir))
    reply = json.dumps({"situation": "Our checkout service was timing out during a sale.", "task": "",
                        "action": "I added a Redis cache", "result": "Latency dropped by 40%."})
    client = LLMClient(SyntheticScriptedProvider(["oops", reply]), reg, call_logger, retry_attempts=2)
    spans, flags, ok = extract_star(client, "Tell me about a time?", ANSWER, 0.0)
    assert ok and spans.result == "Latency dropped by 40%." and flags["task"] == "empty"
    assert call_logger.read()[0]["params"]["temperature"] == 0.0
    failing = LLMClient(SyntheticScriptedProvider(["x", "y", "z"]), reg, call_logger, retry_attempts=2)
    spans, flags, ok = extract_star(failing, "Q?", ANSWER, 0.0)
    assert not ok and set(flags.values()) == {"extraction_failed"} and spans == StarSpans()


# ---------------------------------------------------------------- explanation number consistency


def test_explanation_number_validator():
    allowed = {5.5, 6.0, 3.3, 9.4, 1.0, 10.0, 2.0}
    ok = "Your structure scored 5.5 out of 10. Adding 2 numbers would raise specificity."
    assert validate_explanation(ok, allowed, (2, 4)) == ok
    with pytest.raises(ValueError, match="not present"):
        validate_explanation("You scored 7.2 overall. Good job.", allowed, (2, 4))
    with pytest.raises(ValueError, match="sentences"):
        validate_explanation("Good.", allowed, (2, 4))
    with pytest.raises(ValueError, match="sentences"):
        validate_explanation("A. B. C. D. E.", allowed, (2, 4))
    assert validate_explanation("Score 10.0 here. And 6 there.", allowed, (2, 4))  # 6 == 6.0 numerically
    assert numbers_in("D_str 5.5 and STAR3x 40%") == [5.5, 40.0]


def test_explain_falls_back_to_template_after_retries(cfg, call_logger):
    reg = PromptRegistry(cfg.path(cfg.llm.prompts_dir))
    variables = {"d_str": "5.5", "d_rel": "6.0", "d_spc": "3.3", "d_con": "9.4", "d_comp": "6.1", "n_metric": 1,
                 "n_hedge": 2, "n_filler": 1, "n_tokens": 50, "star_found": "situation, action",
                 "star_missing": "task, result", "question": "Q?", "answer": "A."}
    bad = "You scored 8.7. Great."
    client = LLMClient(SyntheticScriptedProvider([bad, bad, bad]), reg, call_logger, retry_attempts=2)
    text, source = explain(client, reg, variables, 0.0, (2, 4))
    assert source == "template" and "6.1 out of 10" in text and "8.7" not in text
    assert len(call_logger.read()) == 3
    good = "Your answer has a clear situation and action. Add the task and result to reach a higher structure score."
    client = LLMClient(SyntheticScriptedProvider([good]), reg, call_logger, retry_attempts=2)
    assert explain(client, reg, variables, 0.0, (2, 4)) == (good, "llm")
    assert explain(None, reg, variables, 0.0, (2, 4))[1] == "template"


# ---------------------------------------------------------------- engine with test-only stubs


class SyntheticCosineEmbedder:
    """Test-only: answer/question vectors at a fixed angle so cos(e_a, e_q) is known."""

    model_name = "synthetic-cosine"

    def __init__(self, cosine):
        self.c = cosine

    def encode(self, texts):
        a = np.array([1.0, 0.0], dtype=np.float32)
        q = np.array([self.c, np.sqrt(1 - self.c ** 2)], dtype=np.float32)
        return np.stack([a if i == 0 else q for i in range(len(texts))])


def _routes(star=None, ref=None, explanation=None):
    star = star or json.dumps({"situation": "we had an outage.", "task": "", "action": "I rolled back the release.",
                               "result": ""})
    ref = ref or json.dumps({"situation": "Sales fell 20% in Q1.", "task": "I owned the 3 key accounts.",
                             "action": "I ran 12 customer calls.", "result": "Revenue rose 15%."})
    explanation = explanation or "Your situation and action are clear. Add the task and the result next time."
    return SyntheticRoutingProvider([("STAR method", star), ("ideal model answer", ref),
                                     ("interview coach giving brief", explanation)])


def _question(pool="behavioral"):
    return Question(id="q2", pool=pool, text="Tell me about a time when you fixed an outage?",
                    target_clause_ids=[1])


CLAUSES = [JDClause(index_k=1, text="Own incident response.", is_requirement_signal=False, weight_w_k=0.7)]


def test_engine_end_to_end_with_stubs(cfg, call_logger):
    reg = PromptRegistry(cfg.path(cfg.llm.prompts_dir))
    eng = FeedbackEngine(cfg, SyntheticCosineEmbedder(0.6), LLMClient(_routes(), reg, call_logger, 2), reg,
                         compute_bertscore=False)
    answer = ("Um, we had an outage. I think I rolled back the release. It was kind of fast, maybe 2 hours, "
              "and errors fell 90%.")
    f = eng.evaluate(_question(), answer, "a1", CLAUSES)
    assert f.SCS == pytest.approx(0.55) and f.D_str == pytest.approx(5.5)
    assert f.D_rel == pytest.approx(6.0, abs=1e-5)
    assert f.n_metric == 2 and f.D_spc == pytest.approx(10 * 2 / 3)
    assert (f.n_hedge, f.n_filler) == (3, 1)
    assert f.n_tokens == 24 and f.D_con == pytest.approx(10 * (1 - 4 / 24))
    assert f.D_comp == pytest.approx((5.5 + f.D_rel + f.D_spc + f.D_con) / 4)
    assert f.reference_answer == ("Sales fell 20% in Q1. I owned the 3 key accounts. I ran 12 customer calls. "
                                  "Revenue rose 15%.") and f.reference_status == "valid"
    assert f.bertscore_f1 is None and f.explanation_source == "llm" and f.pool == "behavioral"
    assert f.unclipped["D_rel"] == pytest.approx(6.0, abs=1e-5)
    temps = {e["purpose"]: e["params"]["temperature"] for e in call_logger.read()}
    assert temps == {"star_extract": 0.0, "reference_answer": 0.7, "feedback_explain": 0.0}


def test_engine_clips_and_keeps_unclipped(cfg, call_logger):
    reg = PromptRegistry(cfg.path(cfg.llm.prompts_dir))
    none_star = json.dumps({"situation": "", "task": "", "action": "", "result": ""})
    eng = FeedbackEngine(cfg, SyntheticCosineEmbedder(0.05), LLMClient(_routes(star=none_star), reg, call_logger, 2),
                         reg, compute_bertscore=False)
    f = eng.evaluate(_question("technical"), "Maybe maybe maybe maybe.", "a1", CLAUSES)
    assert f.unclipped == pytest.approx({"D_str": 0.0, "D_rel": 0.5, "D_spc": 0.0, "D_con": 0.0}, abs=1e-5)
    assert (f.D_str, f.D_rel, f.D_spc, f.D_con) == (1.0, 1.0, 1.0, 1.0) and f.D_comp == 1.0


def test_engine_star_failure_never_guesses_structure(cfg, call_logger):
    reg = PromptRegistry(cfg.path(cfg.llm.prompts_dir))
    prov = _routes(star="not json")
    eng = FeedbackEngine(cfg, SyntheticCosineEmbedder(0.5), LLMClient(prov, reg, call_logger, 2), reg,
                         compute_bertscore=False)
    f = eng.evaluate(_question(), "We shipped it in 3 days.", "a1", CLAUSES)
    assert not f.star_extraction_valid and f.SCS is None and f.D_str is None and f.D_comp is None
    assert "D_str" not in f.unclipped and f.D_rel == pytest.approx(5.0, abs=1e-5)


def test_engine_empty_answer(cfg, call_logger):
    reg = PromptRegistry(cfg.path(cfg.llm.prompts_dir))
    eng = FeedbackEngine(cfg, SyntheticCosineEmbedder(0.9), LLMClient(_routes(), reg, call_logger, 2), reg,
                         compute_bertscore=False)
    f = eng.evaluate(_question(), "   ", "a1", CLAUSES)
    assert f.answer_empty and f.n_tokens == 0 and f.D_con == 1.0 and f.SCS == 0.0
    assert f.unclipped["D_rel"] == 0.0 and f.D_rel == 1.0
    assert all(v == "empty" for v in f.star_validation_flags.values())


def test_engine_reference_failure_has_no_bertscore(cfg, call_logger):
    reg = PromptRegistry(cfg.path(cfg.llm.prompts_dir))
    hedgy = json.dumps({"reference_answer": "I think we maybe grew 10% and 20% and 30%."})
    eng = FeedbackEngine(cfg, SyntheticCosineEmbedder(0.5), LLMClient(_routes(ref=hedgy), reg, call_logger, 2), reg)
    f = eng.evaluate(_question("technical"), "Answer with 3 details.", "a1", CLAUSES)
    assert f.reference_answer is None and f.bertscore_f1 is None and f.reference_status.startswith("invalid")
    ref_log = [e for e in call_logger.read() if e["purpose"] == "reference_answer"]
    assert len(ref_log) == 3 and "hedge" in ref_log[0]["validation_status"]


@given(cos=st.floats(min_value=-1, max_value=1), n_metric=st.integers(0, 20), hedges=st.integers(0, 30),
       fillers=st.integers(0, 30), extra=st.integers(0, 100),
       present=st.lists(st.booleans(), min_size=4, max_size=4))
def test_scores_stay_in_range(cos, n_metric, hedges, fillers, extra, present):
    n_tokens = hedges + fillers + extra
    spans = StarSpans(**{k: ("x" if p else "") for k, p in zip(D.STAR_KEYS, present)})
    s = D.scs(spans, PHI)
    assert 0.0 <= s <= 1.0 + 1e-12
    vals = [D.clip(v, 1, 10) for v in (D.d_str(s), D.d_rel(cos), D.d_spc(n_metric, 3),
                                       D.d_con(hedges, fillers, n_tokens))]
    assert all(1.0 <= v <= 10.0 for v in vals)
    assert 1.0 <= D.d_comp(*vals) <= 10.0
    assert 0.0 <= D.d_con(hedges, fillers, n_tokens) <= 10.0 or n_tokens == 0


# ---------------------------------------------------------------- real models


@pytest.mark.models
def test_bertscore_matches_reference_implementation(cfg):
    import bert_score

    from recruitbot.stage5_feedback.bertscore_wrap import bertscore_f1, bertscore_identity

    cand, ref = "I rolled back the release and errors fell.", "I reverted the deployment and the error rate dropped."
    expected = bert_score.score([cand], [ref], model_type="roberta-large", lang="en", rescale_with_baseline=False,
                                idf=False)[2]
    assert bertscore_f1(cand, ref, cfg.feedback.bertscore) == pytest.approx(float(expected[0]), abs=1e-6)
    ident = bertscore_identity(cfg.feedback.bertscore)
    assert ident["model_type"] == "roberta-large" and ident["idf"] is False and ident["num_layers"] == 17


@pytest.mark.ollama
@pytest.mark.models
def test_real_feedback_against_ollama(cfg, call_logger):
    from recruitbot.embeddings import get_embedder
    from recruitbot.llm.factory import build_provider

    reg = PromptRegistry(cfg.path(cfg.llm.prompts_dir))
    client = LLMClient(build_provider(cfg, False), reg, call_logger, cfg.llm.json_retry_attempts)
    eng = FeedbackEngine(cfg, get_embedder(cfg.matcher.embedding_model), client, reg)
    answer = ("During a festive sale our checkout API started timing out. I was responsible for restoring it "
              "within the day. I added a Redis cache in front of the pricing service and load-tested it with "
              "5,000 requests per second. Latency dropped by 40% and we lost no orders.")
    f = eng.evaluate(_question(), answer, "a1", CLAUSES)
    for key, span in f.star_spans.model_dump().items():
        if span:
            assert span in " ".join(answer.split()), key
    assert f.star_validation_flags and set(f.star_validation_flags) == set(D.STAR_KEYS)
    assert 1.0 <= f.D_rel <= 10.0 and f.n_metric == 2 and f.n_hedge == 0
    if f.reference_answer is not None:
        assert 0.0 < f.bertscore_f1 <= 1.0
    if f.explanation_source == "llm":
        allowed_numbers = set(numbers_in(call_logger.read()[-1]["rendered_prompt"]))
        assert all(n in allowed_numbers for n in numbers_in(f.explanation))

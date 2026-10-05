"""Algorithm 1 (spec 9.4) as a serializable state machine, plus the [GUARD] lines.

    B <- InitPrompt(R, J, "hiring manager"); ptr <- Q_T; main_asked <- 0; q <- first question from ptr
    while not terminated:
        a_t <- answer; store Turn; append (q_t, a_t) to B (window 8)
        g_t <- ComputeWSGS(a_t, J restricted to q_t.target_clause_ids)
        if max_k WSGS_k > δ and followups_for(main) < max_followups:          # [GUARD]
            q_{t+1} <- LLM.generate(followup, B, argmax_k WSGS_k, faiss_top3)
        else:
            main_asked += 1
            if main_asked >= main_questions_per_session or all pools exhausted: terminate   # [GUARD]
            q_{t+1} <- next unused question from ptr; rotate ptr T -> B -> S -> T (skip empty pools)

Pointer semantics (B-Interview-2): taking a question from ptr advances ptr to the next pool, so the first main
questions come from T, B, S, T, ... In the "control" study condition follow-ups are disabled (non-adaptive).
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field
from spacy.language import Language

from ..config import AppConfig
from ..embeddings import Embedder
from ..llm.base import LLMUnavailableError
from ..llm.client import LLMClient
from ..llm.json_utils import strip_scratchpad
from ..llm.prompts import PromptRegistry
from ..schemas import JDClause, ParsedResume, Question, Turn
from .answer_wsgs import AnswerGaps, compute_answer_wsgs
from .conversation import run_conversation_turn
from .pools import resume_summary, validate_question_text
from .retrieval import BulletIndex


class InterviewError(ValueError):
    pass


class InterviewState(BaseModel):
    pools: dict[str, list[Question]]
    next_index: dict[str, int]
    ptr: int = 0
    main_asked: int = 0
    current_question: Question | None = None
    current_main_id: str | None = None
    followups_for: dict[str, int] = Field(default_factory=dict)
    n_followups: int = 0
    turns: list[Turn] = Field(default_factory=list)
    terminated: bool = False
    termination_reason: str | None = None
    adaptive: bool = True
    pool_events: list[dict[str, Any]] = Field(default_factory=list)
    gaps_log: list[dict[str, Any]] = Field(default_factory=list)  # per answer: s_hat / WSGS per target clause

    @classmethod
    def new(cls, pools: dict[str, list[Question]], adaptive: bool,
            events: list[dict[str, Any]] | None = None) -> InterviewState:
        return cls(pools=pools, next_index={k: 0 for k in pools}, adaptive=adaptive, pool_events=events or [])

    def all_questions(self) -> list[Question]:
        return [q for pool in self.pools.values() for q in pool]


class InterviewEngine:
    def __init__(self, cfg: AppConfig, nlp: Language, embedder: Embedder, client: LLMClient | None,
                 registry: PromptRegistry, parsed: ParsedResume, clauses: list[JDClause]):
        self.cfg = cfg
        self.iv = cfg.interview
        self.nlp = nlp
        self.embedder = embedder
        self.client = client
        self.registry = registry
        self.parsed = parsed
        self.clauses = clauses
        self.clause_by_k = {c.index_k: c for c in clauses}
        bullet_texts = [b.text for b in parsed.bullets if b.section in ("experience", "projects")]
        self.index = BulletIndex(bullet_texts, embedder)

    # ------------------------------------------------------------------ pointer / pools

    def _next_main(self, state: InterviewState) -> Question | None:
        rotation = self.iv.pool_rotation
        for step in range(len(rotation)):
            pool = rotation[(state.ptr + step) % len(rotation)]
            idx = state.next_index.get(pool, 0)
            if idx < len(state.pools.get(pool, [])):
                state.next_index[pool] = idx + 1
                state.ptr = (state.ptr + step + 1) % len(rotation)
                return state.pools[pool][idx]
        return None

    def _terminate(self, state: InterviewState, reason: str) -> None:
        state.terminated = True
        state.termination_reason = reason
        state.current_question = None

    def start(self, state: InterviewState) -> Question | None:
        if state.current_question is not None or state.turns:
            raise InterviewError("interview already started")
        q = self._next_main(state)
        if q is None:
            self._terminate(state, "pools_exhausted")
            return None
        state.current_question = q
        state.current_main_id = q.id
        return q

    def end(self, state: InterviewState) -> None:
        if not state.terminated:
            self._terminate(state, "ended_by_user")

    # ------------------------------------------------------------------ Algorithm 1 step

    def compute_gaps(self, question: Question, answer: str) -> AnswerGaps:
        targets = [self.clause_by_k[k] for k in question.target_clause_ids if k in self.clause_by_k]
        mc = self.cfg.matcher
        return compute_answer_wsgs(answer, targets, self.nlp, self.embedder, mc.tau, mc.clip_negative_similarity)

    def answer(self, state: InterviewState, question_id: str, answer: str, now: str | None = None) -> Turn:
        if state.terminated:
            raise InterviewError("the interview has ended")
        q = state.current_question
        if q is None:
            raise InterviewError("the interview has not started")
        if question_id != q.id:
            raise InterviewError(f"expected an answer to question {q.id}, got {question_id}")
        empty = not answer.strip()
        gaps = None if empty else self.compute_gaps(q, answer)
        turn = Turn(question=q, answer=answer, answer_id=f"a{len(state.turns) + 1}",
                    answer_wsgs_max=None if gaps is None else gaps.max_wsgs, answer_empty=empty,
                    followup_triggered=False, timestamp=now or datetime.now(UTC).isoformat(),
                    gap_clause_k=None if gaps is None else gaps.argmax_k)
        state.turns.append(turn)  # append (q_t, a_t) to B
        if gaps is not None:
            state.gaps_log.append({"answer_id": turn.answer_id, "question_id": q.id, "clause_ks": gaps.clause_ks,
                                   "s_hat": gaps.s_hat, "wsgs": gaps.wsgs})

        main_id = state.current_main_id or q.id
        if (gaps is not None and state.adaptive and gaps.max_wsgs > self.iv.delta
                and gaps.argmax_k is not None
                and state.followups_for.get(main_id, 0) < self.iv.max_followups_per_question):  # [GUARD]
            followup, error = self._generate_followup(state, main_id, gaps.argmax_k)
            if followup is not None:
                turn.followup_triggered = True
                state.followups_for[main_id] = state.followups_for.get(main_id, 0) + 1
                state.n_followups += 1
                state.current_question = followup
                return turn
            turn.followup_error = error  # no follow-up is invented; continue with the next main question

        state.main_asked += 1
        if state.main_asked >= self.iv.main_questions_per_session:  # [GUARD]
            self._terminate(state, "max_main_questions")
            return turn
        nxt = self._next_main(state)
        if nxt is None:  # [GUARD] all pools exhausted
            self._terminate(state, "pools_exhausted")
            return turn
        state.current_question = nxt
        state.current_main_id = nxt.id
        return turn

    # ------------------------------------------------------------------ follow-up generation

    def _main_question(self, state: InterviewState, main_id: str) -> Question:
        for q in state.all_questions():
            if q.id == main_id:
                return q
        raise InterviewError(f"unknown main question {main_id}")

    def _generate_followup(self, state: InterviewState, main_id: str, gap_k: int) -> tuple[Question | None, str | None]:
        if self.client is None:
            return None, "no LLM client available"
        gap = self.clause_by_k[gap_k]
        bullets = [b for b, _ in self.index.top_k(gap.text, self.iv.faiss_top_k)]
        main_q = self._main_question(state, main_id)
        _, instruction = self.registry.render("q_followup", {"gap_clause": gap.text, "main_question": main_q.text,
                                                            "bullets": bullets})
        _, system = self.registry.render("interview_system", {
            "role": self.iv.interviewer_role, "clauses": self.clauses, "resume_summary": resume_summary(self.parsed)})
        last_text: list[str] = [""]

        def validator(text: str) -> str:
            last_text[0] = text
            return validate_question_text(text, self.iv.question_max_words)

        current = instruction
        error = "unknown"
        for _ in range(self.cfg.llm.json_retry_attempts + 1):
            try:
                text = run_conversation_turn(self.client, self.registry, system, state.turns,
                                             self.iv.memory_window_turns, current, "q_followup",
                                             self.cfg.llm.temperature_generation, validator)
            except LLMUnavailableError as exc:
                return None, f"provider_error: {exc}"
            except ValueError as exc:
                error = str(exc)
                _, suffix = self.registry.render("_retry_invalid_output", {
                    "error": error, "previous_response": strip_scratchpad(last_text[0])})
                current = f"{instruction}\n\n{suffix}"
                continue
            fid = f"f{state.n_followups + 1}"
            return Question(id=fid, pool="followup", text=text, target_clause_ids=[gap_k],
                            parent_question_id=main_id), None
        return None, f"invalid after {self.cfg.llm.json_retry_attempts + 1} attempts: {error}"


def condition_is_adaptive(condition: Literal["treatment", "control"] | str | None) -> bool:
    """Study design (spec 15.4): 'control' = fixed, non-adaptive order (no follow-ups); everything else adaptive."""
    return condition != "control"

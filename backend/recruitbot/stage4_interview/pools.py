"""Question pools Q_T, Q_B, Q_S built once per session (spec 9.1).

Generated questions are never invented by code: if the LLM output does not validate after the retries, or a
question is still a near-duplicate after one regeneration, the question is dropped and the drop is logged.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict
from spacy.language import Language

from ..config import AppConfig
from ..embeddings import Embedder
from ..lexicons import load_yaml
from ..llm.client import LLMClient
from ..llm.prompts import PromptRegistry
from ..schemas import JDClause, ParsedResume, Question
from ..text_utils import nfkc

ACTION_PLACEHOLDER = "[ACTION]"


class QuestionOut(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str


class ActionOut(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: str


def validate_question_text(text: str, max_words: int) -> str:
    t = text.strip().strip('"').strip()
    if not t:
        raise ValueError("question is empty")
    if "\n" in t:
        raise ValueError("question must be a single line")
    if not t.endswith("?"):
        raise ValueError("question must end with a question mark")
    if t.count("?") != 1:
        raise ValueError("output must contain exactly one question")
    n = len(t.split())
    if n > max_words:
        raise ValueError(f"question has {n} words (max {max_words})")
    return t


def validate_action(text: str, max_words: int = 20) -> str:
    a = text.strip().strip('"').strip().rstrip(".").strip()
    if not a:
        raise ValueError("action is empty")
    if "\n" in a or "?" in a:
        raise ValueError("action must be a single verb phrase without a question mark")
    if a.lower().startswith(("tell me", "describe")):
        raise ValueError("give only the action phrase, not the whole question")
    n = len(a.split())
    if n > max_words:
        raise ValueError(f"action has {n} words (max {max_words})")
    return a[0].lower() + a[1:]


def resume_summary(parsed: ParsedResume, bullets_per_entry: int = 3) -> str:
    """Compact, factual summary of R for prompts: entries with their first bullets, plus the skills section."""
    lines: list[str] = []
    by_id = {b.id: b for b in parsed.bullets}
    for e in parsed.experience_entries:
        head = e.title or "Role"
        if e.company:
            head += f" at {e.company}"
        if e.dates:
            head += f" ({' – '.join(e.dates)})"
        lines.append(head)
        lines += [f"  - {by_id[b].text}" for b in e.bullet_ids[:bullets_per_entry] if b in by_id]
    for sec in parsed.sections:
        if sec.canonical_name in ("skills", "summary") and sec.text.strip():
            lines.append(f"{sec.canonical_name.title()}: " + "; ".join(
                ln.strip() for ln in sec.text.split("\n") if ln.strip())[:600])
    return "\n".join(lines) if lines else "(no structured resume content was extracted)"


def jd_skills(jd_text: str, nlp: Language) -> list[str]:
    """SKILL entities of the JD, de-duplicated (case-insensitive), in order of first appearance."""
    seen: set[str] = set()
    out: list[str] = []
    for ent in nlp(nfkc(jd_text)).ents:
        if ent.label_ == "SKILL" and ent.text.lower() not in seen:
            seen.add(ent.text.lower())
            out.append(ent.text)
    return out


@dataclass
class PoolBuildResult:
    pools: dict[str, list[Question]]
    events: list[dict[str, Any]] = field(default_factory=list)  # drops, regenerations, bank fills


class PoolBuilder:
    def __init__(self, cfg: AppConfig, nlp: Language, embedder: Embedder, client: LLMClient,
                 registry: PromptRegistry):
        self.cfg = cfg
        self.nlp = nlp
        self.embedder = embedder
        self.client = client
        self.registry = registry
        self.iv = cfg.interview

    # ------------------------------------------------------------------ targets

    def top_clauses(self, text: str, clauses: list[JDClause], n: int) -> list[int]:
        q = self.embedder.encode([text]).astype(np.float64)
        c = self.embedder.encode([cl.text for cl in clauses]).astype(np.float64)
        sims = (c @ q.T).ravel()
        order = sorted(range(len(clauses)), key=lambda i: (-sims[i], clauses[i].index_k))
        return [clauses[i].index_k for i in order[:n]]

    def skill_targets(self, skill: str, clauses: list[JDClause]) -> list[int]:
        pattern = re.compile(r"(?<![A-Za-z0-9])" + re.escape(skill) + r"(?![A-Za-z0-9])", re.IGNORECASE)
        hits = [c.index_k for c in clauses if pattern.search(c.text)]
        return hits if hits else self.top_clauses(skill, clauses, self.iv.target_clauses_per_question)

    # ------------------------------------------------------------------ dedupe

    def _is_duplicate(self, text: str, accepted: list[str]) -> bool:
        if not accepted:
            return False
        vecs = self.embedder.encode([text, *accepted]).astype(np.float64)
        return bool(np.max(vecs[1:] @ vecs[0]) > self.iv.dedupe_similarity_threshold)

    # ------------------------------------------------------------------ generation

    def _ask(self, prompt_id: str, variables: dict[str, Any], schema, validator, purpose: str):
        resp = self.client.generate(prompt_id, variables, self.cfg.llm.temperature_generation, json_schema=schema,
                                    validator=validator, purpose=purpose)
        return resp

    def _generate_unique(self, kind: str, make: Any, accepted: list[str], events: list[dict], label: str,
                         rejected: list[str]) -> str | None:
        """``make(avoid_extra)`` -> (text | None, error). Regenerate once on a near-duplicate, else drop.
        Every rejected near-duplicate is remembered in ``rejected`` and listed as "do not repeat" in all later
        prompts (with a fixed seed an identical prompt would otherwise reproduce the identical question)."""
        text, err = make(list(rejected))
        if text is None:
            events.append({"event": "dropped_llm_failure", "pool": kind, "item": label, "error": err})
            return None
        if self._is_duplicate(text, accepted):
            events.append({"event": "regenerated_duplicate", "pool": kind, "item": label, "first_text": text})
            rejected.append(text)
            text2, err2 = make(list(rejected))
            if text2 is None:
                events.append({"event": "dropped_llm_failure", "pool": kind, "item": label, "error": err2})
                return None
            if self._is_duplicate(text2, accepted):
                events.append({"event": "dropped_duplicate", "pool": kind, "item": label, "text": text2})
                rejected.append(text2)
                return None
            text = text2
        return text

    def build(self, parsed: ParsedResume, clauses: list[JDClause], jd_text: str) -> PoolBuildResult:
        iv = self.iv
        qmax = iv.question_max_words
        summary = resume_summary(parsed)
        events: list[dict[str, Any]] = []
        accepted: list[str] = []
        rejected: list[str] = []
        pools: dict[str, list[Question]] = {"technical": [], "behavioral": [], "situational": []}
        counter = 0

        def add(pool: str, text: str, targets: list[int]) -> None:
            nonlocal counter
            counter += 1
            accepted.append(text)
            pools[pool].append(Question(id=f"q{counter}", pool=pool, text=text, target_clause_ids=targets))

        # Q_T: one question per JD skill (first technical_max, in order of first appearance)
        for skill in jd_skills(jd_text, self.nlp)[: iv.pool_sizes.technical_max]:
            targets = self.skill_targets(skill, clauses)
            clause_texts = [c.text for c in clauses if c.index_k in targets]

            def make_t(avoid_extra, skill=skill, clause_texts=clause_texts):
                r = self._ask("q_technical", {"skill": skill, "clauses": clause_texts, "resume_summary": summary,
                                              "avoid": accepted + avoid_extra}, QuestionOut,
                              lambda o: QuestionOut(question=validate_question_text(o.question, qmax)), "q_technical")
                return (r.parsed.question, None) if r.ok else (None, r.error)

            text = self._generate_unique("technical", make_t, accepted, events, skill, rejected)
            if text is not None:
                add("technical", text, targets)

        # Q_B: one STAR question per experience entry with bullets (up to behavioral_max)
        template_display = self.registry.render("star_question_template", {"action": ACTION_PLACEHOLDER})[1]
        by_id = {b.id: b.text for b in parsed.bullets}
        entries = [e for e in parsed.experience_entries if e.bullet_ids][: iv.pool_sizes.behavioral_max]
        for entry in entries:
            bullets = [by_id[b] for b in entry.bullet_ids if b in by_id]

            def make_b(avoid_extra, entry=entry, bullets=bullets):
                r = self._ask("q_behavioral", {"template": template_display, "title": entry.title,
                                               "company": entry.company, "bullets": bullets,
                                               "avoid": accepted + avoid_extra}, ActionOut,
                              lambda o: ActionOut(action=validate_action(o.action)), "q_behavioral")
                if not r.ok:
                    return None, r.error
                return self.registry.render("star_question_template", {"action": r.parsed.action})[1], None

            text = self._generate_unique("behavioral", make_b, accepted, events, entry.id, rejected)
            if text is not None:
                add("behavioral", text, self.top_clauses(text, clauses, iv.target_clauses_per_question))

        if len(pools["behavioral"]) < iv.pool_sizes.behavioral_min:
            bank = load_yaml(str(self.cfg.path(iv.behavioral_bank)))["questions"]
            for text in bank:
                if len(pools["behavioral"]) >= iv.pool_sizes.behavioral_min:
                    break
                if self._is_duplicate(text, accepted):
                    continue
                events.append({"event": "filled_from_behavioral_bank", "pool": "behavioral", "text": text})
                add("behavioral", text, self.top_clauses(text, clauses, iv.target_clauses_per_question))

        # Q_S: situational dilemmas drawn from the JD; each centred on a different clause (round-robin)
        clause_texts_all = [c.text for c in clauses]
        for i in range(iv.pool_sizes.situational):
            focus = clause_texts_all[i % len(clause_texts_all)]

            def make_s(avoid_extra, focus=focus):
                r = self._ask("q_situational", {"clauses": clause_texts_all, "focus": focus,
                                                "avoid": accepted + avoid_extra},
                              QuestionOut, lambda o: QuestionOut(question=validate_question_text(o.question, qmax)),
                              "q_situational")
                return (r.parsed.question, None) if r.ok else (None, r.error)

            text = self._generate_unique("situational", make_s, accepted, events, f"situational_{i + 1}", rejected)
            if text is not None:
                add("situational", text, self.top_clauses(text, clauses, iv.target_clauses_per_question))

        return PoolBuildResult(pools=pools, events=events)

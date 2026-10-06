# Architecture

## Overview

```
 Browser (React, 127.0.0.1:5173)  ──/api (Vite proxy)──▶  FastAPI (127.0.0.1:8000)
                                                            │
        ┌───────────────────────────────────────────────────┼──────────────────────────────────┐
        ▼                         ▼                         ▼                ▼                 ▼
 Stage 1 Parser          Stage 2 Matcher          Stage 3 ATS        Stage 4 Interview   Stage 5 Feedback
 pdfplumber/python-docx  all-mpnet-base-v2        18 rule criteria   pools + Algorithm 1 STAR (LLM, verbatim)
 TSR headers             M, WSGS, gap list        A, κ, CRI          ConversationChain   SCS, D_* formulas
 en_core_web_trf+ruler                            LLM advice (valid.) FAISS bullets       reference + BERTScore
        │                         │                         │                │                 │
        └──── ParsedResume R ─────┴──── MatchResult M ──────┴── ATSResult A ─┴── Question q_t ─┴── FeedbackResult f
                                                            │
                                     LLM layer (prompts/ files, Ollama default, OpenAI opt-in, JSONL call log)
                                                            │
                                     Session store data/sessions/{id}/ (session.json, llm_calls.jsonl, timings.json)
```

Every stage consumes and produces the Pydantic contracts in `backend/recruitbot/schemas.py`; every tunable value
comes from `config/default.yaml` through `backend/recruitbot/config.py` (unknown keys fail validation).

## Backend packages (`backend/recruitbot/`)

| Module | Responsibility |
|---|---|
| `config.py` | Typed config, SHA-256 config hash, overrides for the sensitivity analysis |
| `schemas.py` | Data contracts R, M, A, q_t, f, RunManifest |
| `text_utils.py`, `lexicons.py`, `nlp.py` | Tokenizers, TSR, date/phone/email regexes; lexicon loaders; spaCy pipeline with the entity ruler before `ner` |
| `embeddings.py` | all-mpnet-base-v2 (normalized, CPU) and the per-session embedding cache |
| `stage1_parser/` | `extract` (PDF incl. two-column order, DOCX incl. tables/lists), `normalize`, `headers` (σ(ℓ)), `entities`, `structure` (bullets, experience entries), `parser` |
| `stage2_matcher/` | `units` (resume units, JD clauses), `formulas` (w_k, WSGS, M, M_weighted, CRI), `matcher` |
| `stage3_ats/` | `metrics_regex`, `keywords` (K_JD, K_res, κ, synonyms), `criteria` (F1–L4), `advice` (validated LLM advice), `scorer` |
| `stage4_interview/` | `pools` (Q_T, Q_B, Q_S, dedupe), `conversation` (ConversationChain + window memory), `retrieval` (FAISS), `answer_wsgs`, `engine` (Algorithm 1 state machine) |
| `stage5_feedback/` | `star` (extraction + verbatim filter), `dimensions`, `lexicon_match` (hedges/fillers), `reference`, `bertscore_wrap`, `explain`, `engine` |
| `llm/` | `prompts` (registry + hashes), `ollama`, `openai_provider`, `factory` (local by default), `client` (render → call → strip scratchpad → parse → validate → retry → structured failure), `call_log` |
| `session_store.py`, `timing.py`, `study.py`, `logging_policy.py` | Session files and retention (study sessions only after a verified export), per-stage latency, SUS formula, screening criteria and background questions, log hygiene |
| `study_export.py` | Addendum 12.6: export of study sessions to `data/eval/` (contact details stripped), SHA-256 verification, export log, the check retention relies on |
| `api/` | FastAPI app (`app.py`) and lazily-loaded shared services (`services.py`) |

## Request flow

1. Study mode first: `GET /api/study/screening-criteria`, `POST /api/study/screening` (ineligible → anonymous row in
   the screening log, enrolment blocked), `GET /api/study/consent`. Then `POST /api/sessions` → session folder;
   provider fixed per session (Ollama unless `allow_cloud=true` and a key exists); study sessions carry participant
   ID, study, consents and screening result; `POST …/background` stores the optional questionnaire (consent-gated).
2. `POST …/resume` → Stage 1 (only extracted text is stored). `POST …/jd` → JD clauses.
3. `POST …/analyze` → Stage 2 (M, gaps) and Stage 3 (A, κ, advice for failed criteria, CRI).
4. `POST …/interview/start` → pools; first question. `POST …/interview/answer` → Algorithm 1 step (Stage 4) and
   feedback (Stage 5); the next question or termination. State is persisted after every step, so the server is
   stateless between requests (except caches).
5. `POST …/sus` (study mode). `GET …/report`, `GET …/timings`, `DELETE …` (removes the whole folder);
   `POST …/withdrawal-request` (study sessions: records participant ID + date for the research team, deletes nothing).
6. Study sessions (participant ID set) are exported to `data/eval/` when the interview ends and when the SUS is
   submitted (`study_export.py`); retention deletes them only after a verified export.

## Algorithm 1 (Stage 4)

`engine.InterviewState` holds the pools, per-pool cursors, the pool pointer, `main_asked`, follow-up counts per
main question, turns and the per-answer gap log. On each answer: ComputeWSGS over the answer's sentences against
the question's target clauses (global w_k); if `max WSGS > δ` and the main question has had fewer than 1 follow-up
(and the session is adaptive), a follow-up is generated through `ConversationChain` with the last 8 turns, the
argmax clause and the FAISS top-3 resume bullets; otherwise `main_asked += 1` and the next main question is taken
with the pointer rotation T → B → S, ending after 8 main questions or when the pools are exhausted.

## LLM usage boundaries

The LLM never produces a number that is shown as a score. It is used for: STAR span extraction (verbatim-checked),
ATS advice (IDs, one sentence, ≤ 40 words), explanations (no number absent from the inputs), question generation
(single question), reference answers (≥ 3 metrics, no hedges). Invalid output is retried with the validation error
appended (2 retries) and then reported as a structured failure; nothing is invented.

## Evaluation harness (`eval/`)

Each script reads only `data/eval/` (or a directory passed explicitly), fails with exit code 2 if its data is
missing, writes to `results/{run_id}/{script}/` with a provenance line in every CSV and a `manifest.json`, and is
re-run end to end by `make reproduce`. `stats.py` evaluates `config/hypotheses.yaml` (confirmatory only once the
hypotheses are frozen); `figures.py` and `make_paper_tables.py` render only from results files. Addendum P12 adds
`power_planning.py`, `fairness_audit.py` and `participant_flow.py` (all in `make reproduce`), `redaction.py` (rating
and answer packets) and `withdrawal.py`. `study_tools.py` holds the operator commands (assign, packets, annotation
import/export, log-flow, export-session, withdraw); none of them writes to `results/`.

## Frontend (`frontend/`)

React 18 + Vite + TypeScript (strict) + Tailwind. Pages: Home/Upload, Analysis, Interview, Report; study mode via
`?study=1`. All numbers are rendered with `String(value)` exactly as received.

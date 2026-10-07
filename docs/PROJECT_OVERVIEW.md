# RecruitBot — complete project overview (state as of 2026-10-07, version 1.2.0 + Phase P14 evaluation)

This document describes everything in the RecruitBot repository end to end: what the system does, how it is built,
every component, the evaluation/study harness, the privacy and data rules, the release files, how it was verified,
and what is still open. It is written so that someone (or another AI assistant) with no prior context can understand
the whole project.

---

## 1. What RecruitBot is

RecruitBot is research software accompanying a paper (authors: Parth Sharma, Aarthy S. L., S. P. Raja). It is a
**five-stage NLP pipeline** that helps job seekers:

1. **parse** their resume,
2. **match** it semantically against a job description (JD),
3. **score** it the way an applicant-tracking system (ATS) might, with concrete advice,
4. run an **adaptive mock interview** whose follow-up questions target the candidate's weakest areas, and
5. give **feedback** on every interview answer (STAR structure, relevance, specificity, confidence).

It also contains the full **evaluation and study harness** that produces every number reported in the paper, and the
tooling for two human-participant studies (a resume study and a four-visit interview study).

**Core design rules (from the build spec, Section 1 "integrity rules"):**
- No fabricated data or placeholder numbers anywhere; no fake values in the UI.
- Every score is a **deterministic formula**. The LLM is used only to extract STAR spans, write explanations/advice,
  generate questions and reference answers — and its output is **validated**, never trusted blindly.
- Synthetic/mock data exists only in `backend/tests/` and `frontend/src/__tests__/`, never in `results/` or `data/eval/`.
- Scripts **fail loudly** (exit code 2, clear message) when real data is missing; nothing is estimated or filled in.
- **Provenance** on every output (run ID, git commit, config hash, input-file SHA-256 hashes).
- Secrets never in the repo (pre-commit secret scan with detect-secrets; gitleaks history scan clean).
- **Local/offline by default**: a local Llama 3 model via Ollama. OpenAI is used only if a key is configured **and**
  the user explicitly enables it for that session. The software makes **no formal privacy guarantee**.

The build followed two specification documents that are in the repo:
- `RECRUITBOT_BUILD_SPEC.md` — phases P0–P11 (the original build).
- `RECRUITBOT_ADDENDUM_SPEC.md` — phase P12 (items 12.1–12.7: fairness audit, participants/screening/flow, power
  planning + ANCOVA, de-identified rating packets, release files, study-data export and withdrawal).

Every phase was committed separately (`phase-N: …`). Git tags (local only, nothing pushed, no remote configured):
`v1.0.0` = end of P0–P11, `v1.1.0` = end of P12, `v1.2.0` = end of P13. Phase P14 (public-data evaluation) is
committed after v1.2.0 and has no tag.

---

## 2. Technology stack

| Area | Technology |
|---|---|
| Language/runtime | Python 3.11.8, dependencies locked with **uv** (`uv.lock`) |
| API | FastAPI 0.111, Pydantic v2 |
| NLP | spaCy 3.7.5 with `en_core_web_trf` 3.7.3 + an `entity_ruler` for SKILL/DEGREE |
| Embeddings | sentence-transformers `all-mpnet-base-v2` (768-d, normalized, CPU) |
| Retrieval | FAISS 1.7.4 |
| LLM orchestration | LangChain 0.2 `ConversationChain` with an 8-turn window memory |
| Local LLM | Ollama `llama3:8b-instruct-q4_K_M` (pinned digest `9b8f3f33…3cb86`) |
| Optional cloud LLM | OpenAI `gpt-4o-2024-08-06` (off by default) |
| Similarity metric | BERTScore with `roberta-large` |
| Statistics | statsmodels, scipy; ICC and Krippendorff's α implemented in `eval/reliability.py` (no GPL dependency since P13.4) |
| PDFs | pdfplumber/pdfminer (reading), reportlab (writing redacted packets) |
| Frontend | React 18 + Vite + TypeScript (strict) + Tailwind; tests with vitest + Testing Library |
| Tooling | GNU make (on Windows: MinGW make), ruff, pre-commit (detect-secrets), GitHub Actions CI |
| Baseline models for evaluation | `intfloat/e5-base-v2`, `BAAI/bge-base-en-v1.5`, TF-IDF, BM25 |

All Hugging Face models are pinned to exact revisions and loaded offline (`HF_HUB_OFFLINE=1`).

---

## 3. Repository layout

```
RECRUITBOT_BUILD_SPEC.md, RECRUITBOT_ADDENDUM_SPEC.md   the two specifications
README.md, PROGRESS.md                                  user guide; build log per phase with test results and open questions
LICENSE (Apache-2.0), NOTICE, THIRD_PARTY_NOTICES.md, CITATION.cff, licenses/META_LLAMA_3_COMMUNITY_LICENSE.txt
Makefile, pyproject.toml, uv.lock, .pre-commit-config.yaml, .secrets.baseline, .github/workflows/ci.yml, .env.example
config/default.yaml        every tunable parameter
config/hypotheses.yaml     pre-declared hypotheses (status: draft)
data/lexicons/             curated lexicons (13 files)
data/sessions/             runtime session data (git-ignored)
data/eval/                 real study data (git-ignored except README.md and fairness/variants.yaml)
prompts/                   every LLM prompt as a versioned file (+ variants/ for robustness tests)
backend/recruitbot/        the application (stages 1–5, LLM layer, API, session store, study helpers)
backend/tests/             all backend tests and the only place synthetic fixtures live
eval/                      evaluation + study harness (21 modules)
frontend/                  React app (4 pages, 5 component files, tests)
scripts/                   check_env, download_models, run_dev, build_degree_patterns, third_party_notices, frontend_cmd
docs/                      architecture, reproducibility, data handling, evaluation protocol, annotation guide,
                           paper deviations, paper text snippets, release checklist, consent text, screenshots
results/                   generated by the harness only (git-ignored)
```

---

## 4. The five pipeline stages (backend/recruitbot)

### Stage 1 — Resume Parser (`stage1_parser/`) → artifact **R** (`ParsedResume`)
- **Extraction** (`extract.py`): PDF (pdfplumber, x/y tolerances 1.5/3, **two-column layout detection** by an empty
  vertical band) and DOCX (incl. tables and list paragraphs). Scanned/unreadable PDFs (< 200 characters) are marked
  `file_format_valid = false`. DOCX page count is estimated as words/500 and flagged as an estimate.
- **Normalization** (`normalize.py`): whitespace, wrapped-line merging, bullet glyphs.
- **Section headers** (`headers.py`): a header-likelihood score σ(ℓ) against a 112-entry header dictionary
  (`headers_112.yaml`); lines with σ ≥ 85 and ≤ 6 tokens become section delimiters; an implicit leading "contact"
  section.
- **Entities** (`entities.py`): spaCy `en_core_web_trf` for ORG, DATE, GPE (LOC mapped to GPE), PERSON; SKILL and
  DEGREE come from an `entity_ruler` (lexicons `skills.txt`, `degree_patterns.jsonl`) placed before the NER; GPEs in
  experience sections that are known companies (`company_gazetteer.txt`) are relabelled ORG.
- **Structure** (`structure.py`): bullets, experience entries (title, company, dates, bullet IDs).
- **Contact**: e-mail, phone, links by regex.
- Only the **extracted text** is stored, never the uploaded file (unless explicitly configured); the uploaded file
  name is never stored.
- `parse_text()` (added in P12) parses plain text through the same code path, used by the fairness audit.

### Stage 2 — Semantic Job Matcher (`stage2_matcher/`) → artifact **M** (`MatchResult`)
- Resume units = experience bullets + skills lines (long skills lines split into chunks of ≤ 6 items).
- JD clauses = bullet lines and sentences; clauses < 4 tokens and boilerplate (EEO, benefits, salary, "about us",
  "how to apply") are dropped; numbered k = 1..K.
- Formulas (paper):
  - `ŝ_k = max_i cos(r_i, j_k)` (negative values clipped to 0)
  - `M = (1/K) Σ_k ŝ_k`
  - clause weight `w_k = α·exp(−λ(k−1)) + β·1[clause contains "must"/"required"/"essential"]`, α=0.7, λ=0.1, β=0.3
  - gap score `WSGS_k = w_k · max(0, τ − ŝ_k)`, τ = 0.40; **gap list** = clauses with WSGS > 0 sorted descending
  - `M_weighted` (used only in ablations)
- **CRI** (Career Readiness Index) = `0.55·M + 0.45·(A/100)`; label "high" if CRI > 0.75, else "not_high".

### Stage 3 — ATS Score Simulator (`stage3_ats/`) → artifact **A** (`ATSResult`)
- **18 rule-based criteria** in four weighted categories (formatting 0.25, keyword 0.30, achievement 0.25, language 0.20):
  - Formatting: F1 section order, F2 date consistency, F3 file format, F4 page length, F5 font uniformity
  - Keyword: K1 JD coverage κ, K2 synonym-normalized coverage, K3 title match, K4 evidence placement
  - Achievement: P1 metric bullets, P2 impact ratio, P3 result-verb pairing, P4 quantified-achievement count, P5 scope indicators
  - Language: L1 action verbs, L2 passive-voice rate, L3 sentence length (8–30), L4 readability (Flesch 30–70)
- `A = (Σ w_i·x_i / Σ w_i) × 100`; κ = share of the JD keywords (skills + noun chunks) found in the resume's
  keyword set K_res, which since Phase P13.2 excludes the contact section, the candidate's name, contact details and
  other people's names, so a name can never change κ, K1–K4 or A.
- For every criterion with x < 0.5, the LLM writes one piece of advice (validated: correct criterion IDs, one
  sentence, ≤ 40 words); invalid output is retried and otherwise reported as a structured failure.

### Stage 4 — Adaptive Mock Interview (`stage4_interview/`) → questions **q_t**
- **Question pools** (`pools.py`): technical (≤ 6), behavioral (2–4, from `behavioral_bank.yaml` + STAR template),
  situational (3); each question targets 2 JD clauses (preferring high-gap clauses); near-duplicates (cosine ≥ 0.90)
  are regenerated.
- **Algorithm 1** (`engine.py`, a persisted state machine): rotate technical → behavioral → situational; after each
  answer compute WSGS of the answer's sentences against the question's target clauses; if max WSGS > δ (0.15) and the
  main question has had no follow-up yet (max 1), generate a **follow-up** through LangChain `ConversationChain`
  (last 8 turns) using the worst clause and the **FAISS top-3** resume bullets; the session ends after 8 main questions
  or when pools run out.
- **Control condition** (for the study): fixed, non-adaptive order, no follow-ups, feedback hidden during practice.

### Stage 5 — Feedback Engine (`stage5_feedback/`) → artifact **f** (`FeedbackResult`)
- **STAR extraction** by the LLM, then a **verbatim check**: every span must be an exact substring of the answer,
  otherwise it is rejected and flagged.
- Scores (each clipped to [1, 10]):
  - `D_str = 10·SCS`, SCS = 0.15·S + 0.20·T + 0.40·A + 0.25·R (presence of each STAR component)
  - `D_rel = 10·cos(answer, question)`
  - `D_spc = 10·min(1, n_metric/3)` (numbers/percentages/money/scale words)
  - `D_con = 10·(1 − (hedges + fillers)/tokens)` (47-item hedge lexicon, filler lexicon)
  - `D_comp = mean of the four`
- **Reference answer** (LLM, must contain ≥ 3 metrics and no hedges) and **BERTScore** (roberta-large) of the answer
  vs. the reference — reported as "semantic similarity to the reference answer", not as quality.
- **Explanation** (2–4 sentences; must contain no number that is not in the inputs).

### LLM layer (`llm/`)
- Prompt registry with SHA-256 hashes; providers `ollama` (default) and `openai`; client pipeline: render → call →
  strip `<scratchpad>` (chain-of-thought) → parse JSON → validate → retry with the validation error (2 retries) →
  structured failure. Temperature 0 for scoring/extraction, 0.7 for generation, seed 42.
- Every LLM call is logged to `data/sessions/{id}/llm_calls.jsonl` (prompt, response, model, latency, validation).

### Other backend modules
- `config.py` (strict Pydantic config from `config/default.yaml`), `schemas.py` (all data contracts),
  `session_store.py` (session folders, retention), `timing.py` (per-stage latency), `logging_policy.py`
  (content-logging libraries pinned to WARNING), `study.py` (SUS formula, screening criteria, background questions),
  `study_export.py` (study-data export, P12.6), `embeddings.py`, `nlp.py`, `text_utils.py`, `lexicons.py`.

---

## 5. API (FastAPI, `backend/recruitbot/api/app.py`, binds to 127.0.0.1:8000)

| Endpoint | Purpose |
|---|---|
| `GET /api/health` | app, Ollama reachability, spaCy and embedding model status |
| `GET /api/config` | effective, secret-free configuration; whether a cloud key exists |
| `GET /api/study/consent` | consent text + approval flag |
| `GET /api/study/screening-criteria` | inclusion/exclusion checklist and background-question options |
| `POST /api/study/screening` | evaluates eligibility; ineligible → anonymous row (date, study, failed IDs) in `screening_log.csv` |
| `POST /api/sessions` | new session (participant ID, study, condition, session index, consents, screening, cloud opt-in); ineligible → 403; participant ID without study → 422 |
| `POST /api/sessions/{sid}/resume` | upload PDF/DOCX (≤ 5 MB) → Stage 1 |
| `POST /api/sessions/{sid}/jd` | job description → JD clauses |
| `POST /api/sessions/{sid}/analyze` | Stage 2 + Stage 3 (M, gaps, A, κ, advice, CRI) |
| `POST /api/sessions/{sid}/interview/start` | build pools, first question |
| `POST /api/sessions/{sid}/interview/answer` | Algorithm 1 step + feedback (hidden for control) |
| `POST /api/sessions/{sid}/interview/end` | end the interview |
| `POST /api/sessions/{sid}/sus` | 10-item System Usability Scale |
| `POST /api/sessions/{sid}/background` | optional background questionnaire (403 without consent; strict allowed values) |
| `GET /api/sessions/{sid}/report` | full session report |
| `GET /api/sessions/{sid}/timings` | per-stage latencies |
| `DELETE /api/sessions/{sid}` | "Delete my data" / "Delete this working copy": removes the session folder (a study copy in `data/eval/` stays) |
| `POST /api/sessions/{sid}/withdrawal-request` | study sessions only (409 otherwise): records participant ID + date in `data/eval/withdrawal_requests.csv` for the research team; deletes nothing |

Steps must happen in order (409 otherwise); unknown sessions → 404; CORS allows only the local frontend.
Study sessions are exported automatically at interview end and SUS submission (see §8).

---

## 6. Frontend (`frontend/`, React, http://127.0.0.1:5173)

- **Pages:** Home/Upload (resume + JD, "run locally" default, cloud toggle with a warning), Analysis (M, gap list with
  clause/ŝ/w/WSGS/best resume line, A with all 18 criteria and advice, κ, CRI + label, parsed resume view), Interview
  (questions, answers, per-answer feedback: four dimensions, D_comp, highlighted STAR spans, reference answer,
  BERTScore, explanation), Report (whole session, export JSON, "Delete my data"; in study mode two buttons
  instead: "Delete this working copy" and "Withdraw from the study").
- **Study mode** (`?study=1`): participant ID + study → **screening checklist** (blocks enrolment if a criterion
  fails) → **consent** (shows a "NOT APPROVED" banner until the ethics approval flag is set; two optional boxes:
  background questions, fairness-audit use) → optional **background questionnaire** → the app; SUS form at the end.
- Footer on every page: **"Built with Meta Llama 3"**. A notice under the header: local/offline by default, no formal
  privacy guarantee.
- All numbers are shown exactly as the backend sends them (`String(value)`), never rounded or invented.
- In study mode (Phase P13.3), "Delete this working copy" deletes only the working copy (its confirmation says the
  study copy stays); "Withdraw from the study" shows the participant ID, explains that the research team will delete
  all their study data before the lock date, and records a withdrawal request — the app never deletes study data
  silently.

---

## 7. Lexicons and prompts

**Lexicons** (`data/lexicons/`): `headers_112.yaml` (section headers), `skills.txt`, `synonyms.yaml`,
`degree_patterns.jsonl` (built by `scripts/build_degree_patterns.py`), `company_gazetteer.txt`, `action_verbs.txt`,
`impact_verbs.txt`, `scale_nouns.txt`, `generic_terms.txt`, `hedges_47.txt`, `fillers.txt`,
`jd_boilerplate_patterns.txt`, `behavioral_bank.yaml`.

**Prompts** (`prompts/`): `ats_advice`, `star_extract` (+ 3 paraphrased variants for robustness tests),
`star_question_template`, `q_technical`, `q_behavioral`, `q_situational`, `q_followup`, `interview_system`,
`interview_conversation`, `reference_answer`, `feedback_explain` (+ fallback), `structure_holistic`,
`_retry_invalid_output`.

---

## 8. Data handling and privacy

- **Session folder** `data/sessions/{id}/`: `session.json` (metadata, extracted resume text and parse, JD, scores,
  interview turns, typed answers, feedback, SUS), `llm_calls.jsonl`, `timings.json`, optional `background.json`.
- **Retention:** sessions older than 30 days are deleted at server start and every 24 h — **except** study sessions
  without a verified, up-to-date export (kept, warning logged). Unreadable sessions are also kept.
- **Logs** contain only IDs, stage names, status codes and timings — never resume/JD/answer text (tested with DEBUG
  logging on a full session).
- **Offline test:** a full real session runs with all non-localhost network access blocked.
- **Study-data export (P12.6):** at interview end and SUS submission, study sessions are copied to
  `data/eval/interview_study/sessions/` or `data/eval/resume_study/sessions/` with the participant's e-mail, phone and
  links stripped (from the parse and from the LLM call log), verified by SHA-256 and logged in `data/eval/export_log.csv`.
  Also available as `python -m eval.study_tools export-session --session-id …`.
- **Withdrawal (P12.6):** `python -m eval.study_tools withdraw --participant-id X [--dry-run]` deletes the
  participant's live and exported sessions and every linked row/file in `data/eval/` (keys, ratings, packets, SUS,
  assignments, export log, linked fairness resumes), replaces their flow rows with one `withdrawn` row, writes a
  receipt (ID + date only) to `data/eval/withdrawals.csv`, and **refuses after `study.analysis_lock_date`** (exit code 3).
- **De-identified rating packets (P12.4):** resumes are parsed, names (contact-section PERSON + re-occurrences),
  e-mails, phones, URLs and address lines become `[REDACTED]`, and the text is rendered into a **new plain PDF** with
  empty metadata. Files where the participant's name tokens still appear elsewhere are **held back** until a human
  runs `study_tools mark-reviewed`. Interview-answer packets redact e-mails, phones, URLs and the participant's name.
- Full details: `docs/DATA_HANDLING.md`.

---

## 9. Evaluation and study harness (`eval/`)

Every script reads real data from `data/eval/` (formats in `data/eval/README.md`), refuses synthetic files there,
writes to `results/{run_id}/{script}/` with a provenance line in every CSV and a `manifest.json` (input hashes,
package versions, model IDs incl. Ollama digest, hardware), and fails with exit code 2 if its data is missing.

| Script | What it evaluates |
|---|---|
| `ner_eval.py` (15.1) | exact-span precision/recall/F1 per entity type (micro, macro, weighted averages) vs the adjudicated gold; section-header detection recall; Cohen's κ on token-level BIO labels between annotators (dataset-specific, no generalization claim) |
| `matching_eval.py` (15.2) | ranking quality on graded relevance judgments (0/1/2, ≥ 15 JDs, ≥ 3 raters, Krippendorff's α between raters): NDCG@1/3/5 and Spearman ρ (Fisher-z averaged over JDs) with bootstrap CIs for M vs TF-IDF, BM25, M_weighted, e5-base-v2 and bge-base-en-v1.5 |
| `ats_eval.py` (15.3) | resume study: A, κ, M, CRI for original vs revised resume against the participant's target JD; blinded recruiter ratings 1–10 (inter-rater ICC); correlation between A and the mean recruiter rating |
| `interview_eval.py` (15.4) | interview study: dimensions by session and group, formula-vs-human agreement (Spearman, ICC, weighted κ), per-participant primary outcome table |
| `ablations.py` (15.5) | M vs M_weighted (NDCG, Spearman); adaptive vs non-adaptive routing (follow-up rate, gap-clause coverage, outcomes); SCS-based D_str vs an LLM holistic structure rating, each against human structure ratings; "feedback with vs without explanation" is reported as "not run" (not in the design) |
| `llm_reliability.py` (15.6) | on ≥ 50 logged answers: STAR extraction rerun 5 times (SD of SCS, span agreement, ICC); agreement of 3 paraphrased prompts with the base prompt; first-attempt and after-retry validation pass rates of advice/explanations; Llama 3 vs GPT-4o only with `--allow-cloud-eval`, otherwise "not run" |
| `sensitivity.py` (15.7) | one parameter varied at a time (α, λ, β, τ, γ, δ, each SCS weight φ ±0.05): NDCG@5, Kendall τ vs default ranking, top-5 gap-list overlap, follow-up trigger rate, share "high readiness", D_str vs human structure ratings |
| `sus.py` | System Usability Scale scores |
| `stats.py` (15.8) | the pre-declared hypotheses: paired/between tests, **ANCOVA (HC3)** with partial η², standardized effect, slope-homogeneity and Shapiro–Wilk checks, pre-declared Mann–Whitney fallback, correlation tests, Holm correction; **refuses confirmatory analysis while hypotheses are draft** unless `--exploratory` (then every output is labelled "EXPLORATORY — hypotheses not frozen") |
| `power_planning.py` (12.3, 13.1) | a-priori sample sizes (α = 0.05/2 = 0.025 for the 2 primary hypotheses, power 0.80; "to recruit" from the whole analysable number; reproduces exactly: ANCOVA d=0.6 → 41 per group analysable / 52 to recruit, d=0.8 → 24/30; Mann–Whitney d=0.6 → 63/79; paired d_z=0.5 → 47/53, d_z=0.4 → 72/80; correlation r=0.3 → 103, r=0.4 → 56 answers) |
| `fairness_audit.py` (12.1) | counterfactual fairness: swaps exactly one attribute (name by gender×region, college tier, location, employment gap 0/6/24 months) on consenting resumes, re-scores M, A, κ, CRI, gap list and the interview stage (temperature 0, seed 42); mean/max change, readiness flips, rank changes, gap top-5 changes, Wilcoxon + Holm; dot plot with bootstrap CIs; optional subgroup report (n ≥ 10, descriptive only) |
| `participant_flow.py` (12.2) | CONSORT counts per stage and arm, dropout reasons, CONSORT diagram |
| `figures.py`, `make_paper_tables.py` | paper figures (PDF + PNG) and LaTeX tables, rendered only from results files |
| `reproduce.py` | `make reproduce`: runs the whole pipeline under one run ID |
| `study_tools.py` | operator commands: `assign` (seeded balanced randomisation), `make-rating-packets`, `mark-reviewed`, `make-answer-packets`, `export-for-annotation`, `import-annotations` (Label Studio / doccano), `log-flow`, `export-session`, `withdraw` |
| `reliability.py` (13.4) | ICC(A,1)/ICC(A,k) with McGraw–Wong CIs and Krippendorff's α (nominal/ordinal/interval/ratio), verified against Shrout & Fleiss (1979), Krippendorff (2011), exact rational computation and the removed libraries' outputs |
| `redaction.py`, `withdrawal.py`, `common.py`, `manifest.py` | helpers |

**Hypotheses** (`config/hypotheses.yaml`, **status: draft**, `n_primary: 2` since Phase P13.1):
- **Primary** (Holm over these two): **H2** blinded recruiter ratings higher after revision (resume study);
  **H3** human-rated overall score at session 4 higher in treatment, adjusted for session 1 (ANCOVA, HC3).
- **Secondary:** H1 ATS score A higher after revision — labelled **"endogenous by construction"**; H4 **validation
  result** — Spearman correlation between D_comp and the human overall rating with its 95% bootstrap CI against the
  target r ≥ 0.5, no significance test against zero; S1–S4: D_comp ANCOVA; gain in human rating; gain in behavioral
  SCS; NDCG@5 of M vs TF-IDF.

**Participants (ethics criteria, in `docs/EVALUATION_PROTOCOL.md`):** inclusion IN1–IN6 (age ≥ 18; final/penultimate
-year UG/PG or graduate ≤ 5 years' experience; targeting SE/DS/BC roles; English resume PDF/DOCX; can type English;
interview study: can attend all four visits); exclusion EX1–EX4 (research team/builders/raters; students taught or
graded by an investigator; pilot participants; unwilling to have resume processed).

---

## 10. Configuration (`config/default.yaml`) — key values

Parser header threshold 85; matcher α 0.7, λ 0.1, β 0.3, τ 0.40; ATS category weights 0.25/0.30/0.25/0.20 and pass
threshold 0.5; CRI γ 0.55, high-readiness threshold 0.75; interview δ 0.15, 1 follow-up max, 8 main questions,
memory window 8 turns, FAISS top-3; feedback SCS weights 0.15/0.20/0.40/0.25, metric divisor 3, clip [1, 10];
LLM Ollama llama3 8B q4_K_M, seed 42, temperatures 0.0/0.7, context 8192, 2 JSON retries; privacy: cloud off,
uploads not stored, 30-day retention; reproducibility seed 12345, 10 000 bootstrap resamples; upload limit 5 MB;
study: consent not approved, `analysis_lock_date` not set.

**Parameter provenance:** the default values (α, λ, β, τ, γ, δ, φ) are those fixed in the specification; the repo
contains no tuning code and no evaluation data was used to set them. How the authors originally chose them is not
confirmed and must be stated in the paper.

---

## 11. How to run

```
make setup        # locked Python deps, all models, frontend deps, git hooks
make check-env    # PASS/FAIL for Python, packages, models, Ollama
make test         # all backend tests (incl. Ollama + models) + frontend tests
make test-fast    # without Ollama/models
make coverage     # full suite; fails if backend/recruitbot or eval/ is below 85 %
make lint         # ruff
make run          # backend 127.0.0.1:8000 + frontend 127.0.0.1:5173
make reproduce    # every analysis under one run ID -> results/{run_id}/
```
Requirements: Python 3.11, uv, Node 20+, Ollama running locally, GNU make, ~12 GB disk for models, 16 GB RAM.

---

## 12. Documentation (`docs/`)

`ARCHITECTURE.md` (components, data flow, request flow, Algorithm 1), `REPRODUCIBILITY.md` (pinned versions, models,
seeds), `DATA_HANDLING.md` (what is stored/transmitted/deleted, export, withdrawal), `EVALUATION_PROTOCOL.md` (every
evaluation and study procedure in plain language), `ANNOTATION_GUIDE.md` (NER/section annotation, rating
instructions), `PAPER_DEVIATIONS.md` (65 entries: every difference between the paper and the code — e.g. SKILL/DEGREE
are lexicon matches, not learned NER; BERTScore is similarity to the reference; ATS improvement is partly
endogenous; latency only with hardware; "local/offline by default", not "privacy-preserving"),
`PAPER_TEXT_SNIPPETS.md` (acknowledgments + code-availability statement), `RELEASE_CHECKLIST.md`,
`consent_text.md` (placeholder awaiting ethics approval), `screenshots/` (end-to-end run from phase 8).

---

## 13. Licence and release

- Code: **Apache-2.0** (chosen by the author). `NOTICE` carries Meta's required notice.
- **"Built with Meta Llama 3"** (exact wording required by the Meta Llama 3 Community License) in README, app footer,
  NOTICE and the paper acknowledgments text.
- `THIRD_PARTY_NOTICES.md`: 7 models, 38 Python and 14 npm packages, each licence verified from its model card or
  package metadata at the pinned version (none left "to verify"), plus a copyleft scan of all 177 Python metadata files (165 installed
  distributions + 12 vendored copies) and all npm packages: **no GPL/AGPL dependency** (pyphen is used under its MPL
  1.1 option; one LGPLv3 component, autocommand, is vendored inside setuptools and not imported by RecruitBot); regenerated
  by `scripts/third_party_notices.py`.
- `CITATION.cff`: version 1.2.0 (since Phase P13), authors in order, placeholder repository URL.

---

## 14. Verification status (2026-10-07)

- **Backend:** 433 tests passed, 0 skipped (`make test`, end of Phase P13; unit, property-based with Hypothesis,
  integration with real models and Ollama, offline network-blocked session, log-hygiene test). Coverage:
  `backend/recruitbot` **98 %**, `eval/` **93 %**. Ollama's model runner crashed natively during two full runs; since
  P13 the provider retries once after an Ollama 5xx and logs it.
- **Frontend:** 24 tests passed; TypeScript strict check clean; production build succeeds.
- `make reproduce` without real data: power planning runs and reproduces the expected table; the pipeline then
  stops loudly at the first missing data set (correct behaviour).
- gitleaks over the full history: no leaks. Only placeholders are tracked under `data/` and `results/`; all test
  fixtures are synthetic.

**Public-data evaluation (Phase P14)** — automated, no human labels; plan committed before any download; run
`20261006T203526Z-aacd183d` (clean commit). Every usable number, with its file and the sentence it supports, is in
`RESULTS_FOR_PAPER.md`. Headlines (30 job postings × 20-resume pools, relevance = same resume category):
- Matching nDCG@5: RecruitBot M 0.514 (95% CI 0.418–0.609); TF-IDF 0.438, BM25 0.441, e5 0.453, bge 0.447 — M is
  highest on average, but the CIs overlap. Spearman ρ: M 0.328 (0.200–0.443).
- M_weighted vs M: +0.025 nDCG@5 (CI −0.013 to 0.061, p = 0.06); +0.024 per-JD Spearman (CI 0.007 to 0.043, p = 0.01).
- Sensitivity: α, λ, β barely change the ranking (Kendall τ ≥ 0.94); τ changes only the gap lists; **no** pair reached
  the "high readiness" label (CRI > 0.75) under any γ.
- Fairness (60 resumes): name variants not applicable (no names in these resumes; none inserted); replacing the
  college by a Tier-1 institute lowered A by 0.096 points on average (Holm p = 0.0007; max single change 9.17);
  location and gap effects not significant after Holm; no readiness label flipped.
- Latency (16-core AMD laptop, RTX 3050 4 GB, torch on CPU): parse 1.7 s, match 1.7 s, ATS rules 4.9 s (medians);
  with local-LLM advice 141 s; interview pool building 104 s.
- Not run (reasons recorded): NER, resume study, interview study, LLM reliability, SUS, participant flow, hypothesis
  tests.

**Not yet verified:**
- No human-participant study data has been run through the study analyses (none exists yet).
- The P12 study-mode screens (screening, background form, new delete message) have component tests but have not
  been clicked through live in a browser (the phase-8 live run predates them).
- Ollama crashed once on this laptop during testing (GPU memory pressure is the likely cause).
- Withdrawal only finds rating/answer packets saved inside `data/eval/`.

---

## 15. Open decisions for the authors (also in `PROGRESS.md`)

1. Review the P13.1 hypothesis set (primary H2 + H3; H1 endogenous; H4 validation vs r ≥ 0.5), then freeze
   `config/hypotheses.yaml` (`status: frozen`, `frozen_on`) **before** data collection; make sure the ethics
   application uses the same α (0.025) and the same recruitment rounding rule.
2. Review `data/eval/fairness/variants.yaml` (names, gender/region assignment, college tiers, city sizes).
3. (Resolved in P13.2: κ is now name-invariant.) Note that city names in the contact section no longer count as
   resume keywords; confirm this is acceptable.
4. Set `study.analysis_lock_date` and state the same date in the consent text.
5. (Resolved in P13.3: study mode has separate "Delete this working copy" and "Withdraw from the study" buttons.)
   The team must process `data/eval/withdrawal_requests.csv` regularly with `study_tools withdraw`.
6. (Resolved in P13.4: the GPL packages were replaced by `eval/reliability.py`; no GPL dependency remains.) pyphen
   (via textstat) is used under its MPL 1.1 option — confirm this is acceptable.
7. Confirm author-name splitting in `CITATION.cff`; replace the placeholder repository URL; optional Zenodo DOI.
8. Consent text must be approved by the ethics committee (then set `study.consent_approved: true`).
9. State in the paper how the default parameter values were originally chosen (not confirmed).

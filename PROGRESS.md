# RecruitBot — Progress Log

The repository root (`RECRUITBOT_V1.0/`) plays the role of `recruitbot/` in spec Section 3: the spec says to put the
spec file at the root of the project folder, so the layout of Section 3 starts here instead of inside an extra
`recruitbot/` subfolder.

---

## Phase P0 — Repository skeleton, secret scan, Makefile, lock file, check_env, CI

**Built**
- Directory skeleton per Section 3 (`config/`, `data/{lexicons,sessions,eval}`, `prompts/variants/`, `backend/recruitbot/{llm,stage1..5,api}`, `backend/tests/`, `eval/`, `results/`, `frontend/`, `scripts/`, `docs/`).
- `.gitignore` (secrets: `.env`, `.env.*`, `secrets/`, `secrets.toml`, `*secret*.toml`; runtime data `data/sessions/*`; real eval data `data/eval/*`; generated `results/*`), `.gitattributes` (LF, binary fixtures). Part of the very first commit.
- `pyproject.toml` + `uv.lock` (uv 0.9.3, CPython 3.11.8). CPU PyTorch from the official CPU index; `en_core_web_trf` 3.7.3 pinned as a wheel URL.
- Resolved key versions: fastapi 0.111.1, pydantic 2.13.5, spaCy 3.7.5, spacy-transformers 1.3.9, en_core_web_trf 3.7.3, sentence-transformers 3.0.1, **transformers 4.41.2** (newest accepted by both spacy-transformers 1.3.x and sentence-transformers 3.0.x), torch 2.3.1+cpu, langchain 0.2.17, langchain-community 0.2.19, langchain-openai 0.1.25, faiss-cpu 1.7.4, numpy 1.26.4, bert-score 0.3.13.
- `config/default.yaml`: every Section 4 key verbatim, plus clearly marked additions (values stated elsewhere in the spec, e.g. 5 MB upload cap, PDF tolerances).
- `Makefile` (setup, setup-python, models, check-env, test, test-fast, test-ci, coverage, lint, run, reproduce, frontend-test). Recipes are shell-agnostic so they run under cmd.exe or sh.
- `.pre-commit-config.yaml`: local `detect-secrets-hook` (version locked in `uv.lock`) with `.secrets.baseline` (0 findings).
- `scripts/check_env.py` (Python version, every package version, spaCy model, Ollama reachability, Llama model pulled + digest), `scripts/download_models.py` (+ `.sh` wrapper), `scripts/frontend_cmd.py`.
- `.github/workflows/ci.yml`: ruff lint + unit tests (excluding tests marked `ollama`/`models`), plus a gitleaks job.
- Machine setup (outside the repo, approved by the user): `make` = MinGW `mingw32-make.exe` copied to `~/.local/bin/make.exe`; models downloaded: `llama3:8b-instruct-q4_K_M` (digest `9b8f3f3385bff4774daf0f2689af7563cc9cd7f9571ffa8aafbc2cc53ff3cb86`), all-mpnet-base-v2, roberta-large, e5-base-v2, bge-base-en-v1.5.

**Test results**
- `make setup && make test` → setup completed; `4 passed`.
- `scripts/check_env.py` → all checks PASS, "ENVIRONMENT READY".
- Secret scan: a planted fake AWS-style key (`planted_fake_key.py`) was staged and `git commit` was **blocked** by detect-secrets ("Secret Type: AWS Access Key, Location: planted_fake_key.py:1"). The file was then unstaged and deleted; it never entered history.

**Open questions**
- Section 15.7 wording about whether defaults were tuned: the user could not confirm (“No clue”). `docs/EVALUATION_PROTOCOL.md` will therefore state only what this codebase can verify (no tuning code or tuning runs exist here) and flag the paper authors' process as unconfirmed.

**Deviations introduced**
- `huggingface_hub` on Windows without Developer Mode races its own symlink probe during parallel downloads (WinError 1314); `download_models.py` probes once and downloads with `max_workers=1`. No effect on results.
- Secret scanner is `detect-secrets` (spec allows it or gitleaks). CI additionally runs gitleaks.

---

## Phase P1 — Schemas, config loader, LLM provider layer, prompt registry, call logging

**Built**
- `backend/recruitbot/config.py`: typed loader for `config/default.yaml` (`extra="forbid"`, so a misspelt key fails loudly), SHA-256 config hash, `$RECRUITBOT_CONFIG` / `$OLLAMA_BASE_URL` overrides, nested `overrides=` for the sensitivity analysis (hash then covers the override).
- `backend/recruitbot/schemas.py`: every Section 5 contract (Entity, Bullet, Section, ParsedResume, JDClause, MatchResult, CriterionResult, ATSResult with exactly 18 criteria, Question, Turn, FeedbackResult, RunManifest) plus documented additions.
- `backend/recruitbot/llm/`: `base.py` (LLMResponse, RawCompletion, errors), `ollama.py` (direct HTTP `/api/chat`, `options={"temperature", "seed": 42, "num_ctx": 8192}`, digest from `/api/tags`), `openai_provider.py` (seed=42, records `system_fingerprint`; imported only on cloud opt-in), `factory.py` (local by default; cloud only with `OPENAI_API_KEY` **and** `allow_cloud=true`; `llm.provider=openai` without opt-in fails loudly), `prompts.py` (file registry, Jinja2 StrictUndefined, SHA-256 per prompt), `json_utils.py` (scratchpad + fence stripping), `call_log.py` (JSONL: prompt id, hash, rendered prompt, raw response, parsed output, model, params, latency, validation status), `client.py` (`generate(prompt_id, variables, temperature, json_schema=None)` with retries appending the validation error, structured failure, never fabricated fallback; `complete_rendered` for LangChain-rendered prompts).
- `prompts/_retry_invalid_output.txt`.

**Test results**
- `uv run pytest backend/tests` → **38 passed** (incl. `test_ollama_round_trip` against the real `llama3:8b-instruct-q4_K_M`, digest recorded and asserted in the call log).
- JSON retry path (invalid JSON → schema failure → valid), structured failure after 3 attempts, provider-unavailable failure, custom-validator rejection, text mode, and cloud gating are tested.
- `ruff check` clean.

**Open questions**: none.

**Deviations introduced**: B-Config-1, B-Schema-1, B-LLM-1, B-LLM-2 in `docs/PAPER_DEVIATIONS.md`.

---

## Phase P2 — Stage 1 parser and its lexicons

**Built**
- Lexicons: `headers_112.yaml` (exactly 112 normalized headers → 20 canonical sections), `skills.txt` (2,104 lower-cased skills), `degree_patterns.jsonl` (98 entity_ruler patterns, generated by `scripts/build_degree_patterns.py`), `company_gazetteer.txt` (798 companies/organisations, many Indian).
- `text_utils.py` (TSR exactly per 6.2 with `Counter` intersection; tokenizers; bullet glyphs; date/phone/email/link regexes), `lexicons.py`, `nlp.py` (en_core_web_trf + entity_ruler **before** `ner`, `overwrite_ents=false`, LOWER token patterns from the pipeline tokenizer).
- `stage1_parser/`: `extract.py` (pdfplumber `x_tolerance=1.5, y_tolerance=3`, line rebuild, two-column detection → left then right, font families with subset/style suffix stripping, `< 200` chars → `file_format_valid=false` + warning, no OCR; python-docx paragraphs + table cells in document order, run/style fonts, `ceil(words/500)` pages marked as estimate), `normalize.py`, `headers.py` (σ(ℓ), eligibility, segmentation, implicit contact section), `entities.py` (label mapping, LOC→GPE, gazetteer promotion), `structure.py` (bullets, experience entries), `parser.py` (`ResumeParser.parse → ParsedResume`, warnings for missing experience/education/contact).
- Synthetic fixtures (generator committed): `synthetic_resume_01.pdf/.docx`, `synthetic_resume_02_two_column.pdf`, `synthetic_resume_03_scanned.pdf`.

**Test results**
- `uv run pytest backend/tests` → **116 passed** (P2: 78 tests, incl. Section 16 TSR exact/partial/empty, the 112-count test, 37 dotted/undotted degree forms + full forms + false-positive checks, PDF vs DOCX identical section sets, two-column order, scanned PDF).
- `ruff check` clean.

**Observations**
- On the two-column fixture, en_core_web_trf labels "Swiggy" as PERSON, so that entry's company is `null` (not guessed). Recorded in B-Parser-3.

**Open questions**: none.

**Deviations introduced**: B-Text-1, B-Parser-1…7, B-Lexicon-1, B-Lexicon-2.

---

## Phase P3 — Stage 2 semantic matcher and WSGS

**Built**
- `stage2_matcher/formulas.py`: w_k, WSGS_k, ŝ_k (max over units, clipped at 0), M, M_weighted (ablation only), gap ordering (WSGS desc, ties by smaller k), CRI and the strict readiness label.
- `stage2_matcher/units.py`: resume units (experience bullets; skills lines, >12 comma items split into chunks of ≤6; project bullets when `include_projects`), JD clauses (bullets, spaCy sentences, ≥4 tokens, boilerplate regexes, order kept, `K == 0` → validation error).
- `stage2_matcher/matcher.py`: batch encoding, s_ik = r_i·j_k, MatchResult (+ internals with M_weighted and the similarity matrix, never shown to users).
- `embeddings.py`: all-mpnet-base-v2 with `normalize_embeddings=True` on CPU; `CachedEmbedder` (per-session cache).
- `data/lexicons/jd_boilerplate_patterns.txt`.

**Test results**
- `uv run pytest backend/tests` → **153 passed**. P3 adds all Section 16 matcher tests (w_k 0.7 and 0.873111527; WSGS 0.0 / 0.105 / 0.2619334581; M = 0.4; CRI 0.69 → not_high; boundary 0.75 → not_high), hypothesis properties (0 ≤ WSGS_k ≤ (α+β)τ, WSGS non-increasing in ŝ, M and CRI in [0,1], gap list sorted), and deterministic encoding (identical arrays on two runs; identical MatchResult with and without the cache).
- `ruff check` clean.

**Open questions**: none.

**Deviations introduced**: B-Matcher-1…4.

---

## Phase P4 — Stage 3 ATS simulator, 18 criteria, advice, CRI

**Built**
- Lexicons: `action_verbs.txt` (241 lemmas), `impact_verbs.txt` (71 forms), `scale_nouns.txt` (210), `generic_terms.txt` (126), `synonyms.yaml` (441 entries).
- `stage3_ats/metrics_regex.py` (percent, currency, multiplier, plain quantity + scale noun; excludes years 1950–2035, phones, dates), `keywords.py` (K_JD, K_res, κ, synonyms, term location), `criteria.py` (F1–F5, K1–K4, P1–P5, L1–L4 exactly per 8.2, each with an evidence string), `advice.py` (Pydantic schema, validator: known IDs only, none missing/duplicated, one sentence ≤ 40 words), `scorer.py` (weights = category weight / count, Σw asserted = 1 ± 1e-9, A, category subtotals, advice only for failed criteria, CRI + readiness label).
- `prompts/ats_advice.txt` with the `<scratchpad>` instruction; the scratchpad is stripped before parsing and kept in the call log.

**Test results**
- Full suite `uv run pytest backend/tests` → **205 passed**; `ruff check` clean. `test_p4_ats.py` alone → **52 passed** (each of the 18 criteria on crafted inputs with hand-computed x; weights; A = 100 / 0 / 25; P4/L1 v=4 → 0.5; hypothesis: A bounded and monotonic in each x_i; metric regex inclusions/exclusions; advice validator rejects malformed JSON, unknown IDs, duplicates, missing IDs, multi-sentence and > 40-word advice; real-pipeline lemma/passive features; real Ollama advice run).
- Observed on the synthetic fixture with the real Llama model: advice JSON valid on the first attempt; one call took ≈ 67 s because the 4 GB RTX 3050 holds only 48 % of the model (52 % runs on CPU, per `ollama ps`).

**Open questions**: none.

**Deviations introduced**: B-ATS-1…5.

---

## Phase P5 — Stage 4 adaptive interview, Algorithm 1, FAISS

**Built**
- `stage4_interview/pools.py`: Q_T (first 6 JD SKILL entities in order of appearance; targets = clauses containing the skill, else top-2 by cosine), Q_B (one STAR question per experience entry with bullets, up to 4; LLM fills the ACTION slot of the fixed template; bank fill to `behavioral_min`), Q_S (3 situational dilemmas from the JD); top-2 clause targets; near-duplicate (cos > 0.90) regenerate once, then drop + log; LLM failures dropped + logged, never invented.
- `stage4_interview/conversation.py`: LangChain 0.2 `ConversationChain` + `ConversationBufferWindowMemory(k=8)` with a provider adapter (local by default, logged).
- `stage4_interview/retrieval.py`: per-session `faiss.IndexFlatIP` over normalized resume-bullet embeddings; top-3 for the gap clause.
- `stage4_interview/answer_wsgs.py`: ComputeWSGS over answer sentences vs the question's target clauses with their global w_k.
- `stage4_interview/engine.py`: Algorithm 1 + [GUARD]s as a serializable `InterviewState` (pointer rotation T→B→S, ≤ 1 follow-up per main question, termination after 8 main questions or exhausted pools, user end, empty answers never trigger follow-ups, control condition non-adaptive).
- Prompts: `interview_system.jinja`, `interview_conversation.txt`, `q_technical.jinja`, `q_behavioral.jinja`, `star_question_template.txt`, `q_situational.jinja`, `q_followup.jinja`. Lexicon: `behavioral_bank.yaml` (32 STAR prompts).

**Test results**
- Full suite `uv run pytest backend/tests` → **230 passed** (2 min 45 s); `ruff check` clean.
- Section 9 acceptance with test-only stub embeddings: a high-WSGS answer triggers exactly one follow-up; a second high-WSGS answer to the same main question does not; rotation is T, B, S, T, B, S, T, B; the session terminates after 8 main questions; plus memory window, FAISS, pools, dedupe/drop, failure paths.
- Integration test against the real Ollama Llama 3 with scripted answers passes (reduced session: 3 main questions). In an exploratory run of the same setup all three main answers triggered a follow-up (max WSGS 0.22, 0.28, 0.25 > δ = 0.15), each follow-up cited a real resume bullet retrieved by FAISS, no second follow-up was asked for the same main question, and the session ended with `max_main_questions`. Generation calls took 3–8 s each.

**Open questions**: none.

**Deviations introduced**: B-Interview-1…8; A4 updated (ConversationChain works with the pinned versions, no fallback needed).

---

## Phase P6 — Stage 5 feedback engine

**Built**
- Lexicons: `hedges_47.txt` (exactly the 47 spec entries), `fillers.txt` (the 14 spec entries).
- `stage5_feedback/lexicon_match.py` (global longest-first, non-overlapping phrase counting), `dimensions.py` (SCS with φ = 0.15/0.20/0.40/0.25, D_str, D_rel, D_spc, D_con, clipping to [1, 10] before D_comp; unclipped values kept), `star.py` (LLM extraction at temperature 0, verbatim validation → `non_verbatim_rejected`), `reference.py` (temperature 0.7; ≥ 3 metrics, no hedges, four STAR parts for behavioral questions), `bertscore_wrap.py` (roberta-large, lang=en, no rescaling, no idf), `explain.py` (2–4 sentences, no number absent from the inputs; retry, then template fallback), `engine.py` (`FeedbackEngine.evaluate → FeedbackResult`, pool type stored with every answer).
- Prompts: `star_extract.txt`, `reference_answer.jinja`, `feedback_explain.jinja`, `feedback_explain_fallback.jinja`.

**Test results**
- Full suite `uv run pytest backend/tests` → **251 passed** (3 min 48 s); `ruff check` clean.
- Section 16: SCS(situation + action) = 0.55 → D_str 5.5; D_spc(1) = 3.3333; D_con(2 hedges + 1 filler, 50 tokens) = 9.4; D_rel(cos 0.05) raw 0.5 → 1.0; D_comp(5.5, 6.0, 3.3333, 9.4) = 6.0583; "i'm not sure, maybe" → n_hedge = 2. Lexicon test (47 entries, disjoint from fillers), verbatim-rejection test, explanation number validator test, hypothesis range properties, BERTScore equivalence with `bert_score.score` (1e-6), and a real Ollama feedback run.
- Exploratory real run (behavioral answer, 39 tokens): all four spans verbatim, SCS 1.0, D_comp 7.06, reference valid on first attempt, BERTScore F1 0.844, LLM explanation valid on first attempt; ≈ 60 s per answer (STAR 10 s, reference 31 s, explanation 14 s, plus BERTScore).

**Open questions**: none.

**Deviations introduced**: B-Feedback-1…6. Schema: `SCS`, `D_str`, `D_comp` are nullable (only when STAR extraction fails).

---

## Phase P7 — API, session store, retention, delete, offline test

**Built**
- `session_store.py` (data/sessions/{id}/session.json, llm_calls.jsonl, timings.json; atomic writes; per-session locks; retention sweep), `timing.py` (per-stage wall-clock latency), `study.py` (SUS formula), `logging_policy.py`, `api/services.py` (lazy model loading, per-session embedding cache, per-session LLM client), `api/app.py` (all Section 12 endpoints + timings/consent/SUS; typed responses; 404/409/413/415/422/400 with `detail`; CORS limited to the frontend origins; retention sweep on start and every 24 h).
- `docs/consent_text.md` placeholder (NOT APPROVED banner until `study.consent_approved: true`).

**Test results**
- Full suite → **268 passed** (266 in the first run; the two Ollama tests failed only because the Ollama server was down after a laptop crash, and both passed on rerun after restarting it). `ruff check` clean.
- Offline test: a complete session (upload → JD → analyze → interview → feedback → report) with `provider=ollama` while every non-localhost `connect` and DNS lookup was blocked: **no outbound attempt**, all LLM calls on Ollama.
- Log test: with the root logger at DEBUG, no resume, JD or answer fragment appeared in logs or stdout/stderr. (First run failed: pdfminer logged raw PDF text at DEBUG → fixed by the logging policy.)
- Synthetic-LLM flow covers every endpoint, the control condition (feedback hidden, no follow-ups), no original upload stored, and timings for all stages.

**Open questions**: none.

**Deviations introduced**: B-API-1, B-Privacy-1.

---

## Phase P8 — Frontend (React 18 + Vite + TypeScript strict + Tailwind)

**Built** (`frontend/`)
- Pages: **Home/Upload** (resume, JD, optional job title, "Run locally (default)" / "Allow cloud model" toggle — disabled when the server has no key, explicit warning that resume text would be sent to OpenAI), **Analysis** (M, A, κ, CRI + readiness; gap list ranked by WSGS with ŝ_k, w_k and the best-matching resume line; 18 criteria with x, weight, evidence and LLM advice only when valid; collapsible parsed sections with entities highlighted by label; parse warnings), **Interview** (chat with pool type, optional timer; after each answer: D_str, D_rel, D_spc, D_con, D_comp, SCS, counts, STAR spans highlighted in the answer, expandable reference answer, BERTScore labelled "semantic similarity to the reference answer", explanation; hidden feedback in the control condition; resumes a saved interview), **Report** (summary, per-answer scores, stage latencies, JSON export, "Delete my data"), **Study mode** `?study=1` (participant ID, condition, session index, consent text from `docs/consent_text.md` with a NOT APPROVED banner, SUS questionnaire).
- Typed API client (`src/api.ts`), schema mirrors (`src/types.ts`); every API call has loading and error states (with retry where useful). Numbers render via `String(value)`.
- `scripts/run_dev.py` (`make run`: backend on 127.0.0.1:8000 + Vite on 127.0.0.1:5173 with `/api` proxy). Makefile: `setup` installs the frontend, `test` runs vitest, `lint` runs `tsc --noEmit`.

**Test results**
- Frontend: `npm run test` → **15 passed** (scores rendered exactly as received; Num never rounds; 18 criteria + advice only when valid; gaps; feedback dims/D_comp/BERTScore exact and "unavailable" when null; STAR and entity highlighting; NOT APPROVED banner; Home local-by-default + cloud warning; Analysis error/retry state; study-mode consent gate). `tsc --noEmit` clean; `vite build` succeeds.
- Backend: full suite rerun after the P8 fixes → **268 passed, 1 failed**: `test_wsgs_bounds` failed Hypothesis's timing-only `too_slow` health check while the dev servers and Ollama were loading the machine; it passes in isolation. The suite now loads a Hypothesis profile with `deadline=None` and `too_slow` suppressed (correctness checks unchanged); the property tests then pass (100 passed in the fast subset).

**Manual end-to-end run on the synthetic resume** (2026-10-06, `make run`, local Llama 3 via Ollama; screenshots in `docs/screenshots/`)
1. `01_home_upload.jpg` — Home with `synthetic_resume_01.pdf` attached (attached programmatically through a `DataTransfer` because the automation browser cannot open the OS file picker), JD and title filled; local model selected, cloud option disabled (no key).
2. Clicked **Analyze** in the UI → loading states per stage → `02_analysis_scores_gaps.jpg`: M = 0.40350025842385934, A = 69.26824875773133, κ = 0.15384615384615385, CRI = 0.5336322615429137 (not high). These match `/report` byte-for-byte. Gap list: clause #3 (WSGS 0.0997695067099207), #2, #4.
3. `03_analysis_criteria_advice.jpg` — criteria with evidence; failed criteria show Llama advice (status `valid`). `04_analysis_entities.jpg` — experience section with ORG/DATE/SKILL highlighting.
4. Interview (session 1): pools built (6 technical, 2 behavioral, **1 situational**). `05_interview_feedback.jpg` — first answer scored D_comp 7.887918766105851, all four STAR spans verbatim, explanation from the LLM; **BERTScore unavailable** because the reference answer failed all 3 attempts.
5. Findings and fixes during the run (each recorded as a deviation and covered by tests):
   - React StrictMode ran the start effect twice → a second `/interview/start` got a correct 409 but the UI showed an error banner. Fixed: init runs once, and a 409 reloads the saved interview.
   - Reference answer failed with "Invalid control character" (raw line breaks inside JSON strings) → B-LLM-3.
   - Only 1 of 3 situational questions survived de-duplication → B-Interview-9.
   - Reference retries did not name the offending hedge word → B-Feedback-7.
6. Restarted with the fixes; session 2 (same resume/JD; setup calls made with curl, interview in the UI): pools 6/2/**3**, no drops. Answer 1 (vague, hedged): D_comp 3.7671595348656264, 3 hedges + 1 filler, max WSGS 0.067 < δ → no follow-up. Answer 2 (off-topic): max WSGS 0.27892846940812677 > δ → **follow-up generated** referencing the candidate's CI/CD bullet (retrieved by FAISS); reference answer valid, BERTScore 0.8219197988510132. `06_interview_followup.png`.
   - Observation (not fixed, LLM limitation): the follow-up text attributes the CI/CD bullet to Wipro, but the resume places it at Infosys. Generated question wording can misattribute details; scores are unaffected.
7. Ended the interview from the UI (`ended_by_user`). `07_report.png` — report with exact values and measured stage latency on this machine (e.g. stage3_ats 54.1 s, stage4_pools 93.4 s, stage5_feedback 157.1 s for the answer whose reference needed retries, 70.8 s for the next).
8. `08_study_mode_consent.png` — study mode with the NOT APPROVED banner. Filled participant ID `SYNTH-P01`, agreed, submitted SUS (all items = 3) → stored score 50.0.
9. **Delete my data** → session folder removed, `/report` → 404, app returned to Home. Demo session 1 deleted via the API. A scan of all dev-server logs found no resume, JD or answer text.

**Open questions**: none.

**Deviations introduced**: B-Frontend-1, B-Frontend-2, B-LLM-3, B-Interview-9, B-Feedback-7.

---

## Phase P9 — Evaluation and study harness (spec 15.1–15.9)

**Built** (`eval/`)
- `common.py` (run directories `results/{run_id}/{script}/`, provenance comment on the first line of every CSV, input SHA-256 tracking, `DataMissingError` = exit code 2 with a clear message, synthetic-data guards), `manifest.py` (`RunManifest`: run_id, git commit (+ `-dirty`), config hash, package versions, model identifiers incl. Ollama digest, decoding params, seeds, hardware (OS, CPU, RAM, GPU), input file hashes, timestamp).
- `ner_eval.py` (15.1), `matching_eval.py` (15.2: TF-IDF, BM25, mpnet M, mpnet M_weighted, e5-base-v2, bge-base-en-v1.5; NDCG@1/3/5; Spearman + Fisher z; bootstrap CIs over JDs; Krippendorff α), `ats_eval.py` (15.3, with the endogeneity caveat), `interview_eval.py` (15.4), `ablations.py` (15.5), `llm_reliability.py` (15.6), `sensitivity.py` (15.7), `stats.py` + `sus.py` (15.8), `figures.py` + `make_paper_tables.py` (15.9), `reproduce.py` (`make reproduce`).
- `config/hypotheses.yaml` (6 pre-declared hypotheses, **status: draft**), `data/eval/README.md` (all input formats), `prompts/variants/star_extract_v1..v3.txt`, `prompts/structure_holistic.txt`.

**Test results**
- `test_p9_eval.py` → **21 passed**: stats (test selection by Shapiro rule, Hedges g, Holm, power, bootstrap determinism, SUS), NDCG = sklearn (hypothesis, ties, 1e-9), guards (synthetic data can never reach results/; synthetic_* files in data/eval are refused), every script fails loudly on an empty data dir and writes nothing, `make reproduce` on the real (empty) `data/eval/` fails loudly at the first analysis, interview/SUS/reliability/stats/figures/tables on synthetic data (no models), and the full harness on synthetic data with the real models. An autouse check asserts that `results/` is unchanged by every test.
- Sanity of the synthetic run: PDF and DOCX copies of the same resume score identically on all six systems; varying τ changes gap-list overlap (Jaccard 0.694) but not the ranking, as the formulas predict.
- Full backend suite `uv run pytest backend/tests` → **290 passed** (9 min 51 s); `ruff check` clean.

**Deviations introduced**: B-Eval-1…4.

**Open questions**
- `config/hypotheses.yaml` must be reviewed and frozen by the research team before data collection.
- `participants.csv` needs a `jd_file` column (not in the spec's list) — please confirm this matches the planned study protocol.

---

## Phase P10 — Study tools: assignment, rating packets, annotation export/import, SUS form, consent banner

**Built**
- `eval/study_tools.py` subcommands: `assign` (shuffle with `global_seed` = 12345, balanced alternation), `make-rating-packets` (blinded file IDs, shuffled, split into packets; DOCX metadata cleared; PDFs flagged for a manual metadata check; key written to `KEY_do_not_share/`), `make-answer-packets` (blinded answers without participant/condition/session; separate key), `export-for-annotation` (parser text → `ner_gold/texts/`, Label Studio tasks + labelling config, doccano JSONL), `import-annotations` (Label Studio JSON or doccano JSONL → `ner_gold/{annotator}/{doc_id}.jsonl`, labels and offsets validated).
- SUS questionnaire and consent screen with the NOT APPROVED banner were built in P8 (frontend study mode) and the SUS endpoint in P7.

**Test results**
- `test_p10_study_tools.py` → **7 passed** (seeded + balanced assignment, determinism, blinded packets contain no participant IDs or phases, DOCX author cleared, answer packets hide condition/session, Label Studio and doccano import round trips, invalid labels/offsets rejected, every subcommand exits 2 on missing input, export with the real parser).

**Dry run (2026-10-06, synthetic inputs in a temp folder, CLI as a researcher would use it)**
1. `assign` on 8 participants → 4 treatment / 4 control, identical on rerun.
2. `make-rating-packets --packets 2` on 3 participants → 6 blinded PDFs (`R175f0cd2.pdf`, …) in 2 packets, rating template, instructions, anonymization notes (PDF metadata to check), key in `KEY_do_not_share/rating_key.csv`.
3. `make-answer-packets` → `answers_for_raters.csv` (answer_id, question, answer + empty rating columns) and a separate key.
4. `export-for-annotation` on a synthetic resume → `ner_gold/texts/synthetic_r1.txt`, `label_studio_tasks.json`, `label_studio_config.xml`, `doccano.jsonl`.
5. `import-annotations` of a doccano export (Infosys/ORG, Python/SKILL, B.Tech/DEGREE) → `ner_gold/synthetic_annotator_a/synthetic_r1.jsonl` with validated offsets.
6. **Bug found by the dry run:** a non-existent `--sessions-dir` raised a raw `FileNotFoundError` traceback (exit 1). Fixed: every subcommand checks its inputs and exits 2 with "ERROR (missing evaluation data): …"; regression test added for all subcommands.

**Open questions**: none.

**Deviations introduced**: none beyond B-Eval-1 (rating key format).

---

## Phase P11 — Documentation, coverage, final checks

**Built**
- `README.md` (overview, requirements, quick start, `make` targets, evaluation, layout), `docs/ARCHITECTURE.md`, `docs/REPRODUCIBILITY.md` (pinned versions incl. the transformers 4.41.2 decision, model revisions and the Ollama digest, seeds/temperatures, `make reproduce`, platform notes, build hardware), `docs/DATA_HANDLING.md` (what is stored, where, for how long; what is transmitted under each provider; logs; "no formal privacy guarantee"), `docs/EVALUATION_PROTOCOL.md` (every procedure 15.1–15.8 in plain language, JD-selection template, parameter-provenance statement), `docs/ANNOTATION_GUIDE.md` (entity/section annotation, relevance judgments, recruiter and answer ratings), `docs/PAPER_DEVIATIONS.md` (index of all 59 entries: A1–A11 from spec Section 19, 48 build-time entries).
- CI: added a frontend job (npm ci, `tsc --noEmit`, vitest, build) next to the backend and gitleaks jobs.

**Test results**
- `make coverage` (full backend suite incl. Ollama and model tests) → **297 passed** in 10 min 1 s; coverage of `backend/recruitbot` **97.86 %** (gate 85 %).
- `make lint` clean (ruff + `tsc --noEmit`); `make frontend-test` → **15 passed**.
- `results/` and `data/sessions/` contain only `.gitkeep`; no `.env` or secret files are tracked; detect-secrets baseline has 0 findings and the hook passed on every commit.

**Final deliverables checklist (spec Section 18)**
- [x] All five stages implemented per Sections 6–10, formulas matching the paper (differences listed in PAPER_DEVIATIONS).
- [x] All Section 16 tests passing; coverage 97.86 % ≥ 85 %.
- [x] API and frontend run locally with `make run`; no hardcoded or mock values in production paths (mocks/synthetic data only in `backend/tests/` and `frontend/src/__tests__/`).
- [x] Runs fully offline with Ollama (network-block test passing).
- [x] Evaluation harness complete, failing loudly without real data, producing provenance-stamped results and LaTeX tables.
- [x] `docs/PAPER_DEVIATIONS.md` lists every difference.
- [x] No secrets anywhere in git history: `gitleaks detect --log-opts=--all` (gitleaks 8.30.1, official Windows release, SHA-256 verified against the release checksums, run from the session scratch folder — nothing installed) → **14 commits scanned, no leaks found** (2026-10-06).
- [x] `PROGRESS.md` complete for every phase.

**Open questions (consolidated)**
1. Parameter provenance (15.7): were α, λ, β, τ, γ, δ, φ chosen purely by design heuristics? The docs currently state only what the codebase can verify.
2. `config/hypotheses.yaml` is a draft: review, edit and freeze (`status: frozen`, date) before collecting data.
3. Resume-study input needs a `jd_file` per participant (not in the spec's column list) — confirm it matches the protocol.
4. `docs/consent_text.md` is a placeholder pending ethics approval (the UI shows NOT APPROVED until `study.consent_approved: true`).

---

# Phase P12 — Addendum (`RECRUITBOT_ADDENDUM_SPEC.md`)

User decisions recorded for P12: licence **Apache-2.0** (chosen by the user after a plain-language explanation);
the user asked me to create the version tags (local only).

## P12.1 — Counterfactual fairness audit

**Built**
- `ResumeParser.parse_text()` — parses extracted text through the same code path as file parsing (`_from_extracted`).
- `eval/fairness_audit.py` — consent filter (refuses resumes without `fairness_consent=yes`), span location from parser output, exactly-one-span substitution, gap shifting, re-scoring (M, A, κ, CRI, gap list), interview stage at temperature 0 / seed 42 (target-clause sets, follow-up decisions on logged answers), metrics (mean |Δ|, max |Δ|, readiness flips, rank changes, gap top-5 changes, Wilcoxon per level, Holm within attribute), dot plot with bootstrap CIs, optional subgroup report (n ≥ 10, descriptive only), LaTeX table via `make_paper_tables.py`, added to `make reproduce`.
- `data/eval/fairness/variants.yaml` (tracked, **draft**): 72 names (3 genders × 4 regions × 6), 9 colleges, 5 locations, 3 gap levels.

**Test results** — `test_p12_fairness.py` → **12 passed**: gap shifting (0/6/24 months, other dates unchanged, formats and capitalisation preserved), not-applicable cases (single entry, year-only, "Present"), exactly one changed span per variant, missing span → `not_applicable` (never guessed), variants-file minimums, fail-loudly on empty data, `parse_text` reproduces file parsing exactly, and a full audit on synthetic data with the real models (no-consent resume refused; interview stage ran at temperature 0; M invariant to name/location).

**Finding (reported, not hidden).** On synthetic data, 15 of 72 names changed κ by −1/7 and A by −2.14 for one resume × JD pair, with M unchanged. Cause, verified: K_res uses noun chunks of the whole resume, and `en_core_web_trf` is context-sensitive — e.g. "Lakshmi Iyer" instead of "Ananya Rao" changes the chunking of an unrelated bullet ("Tableau dashboards" → "• Built Tableau dashboards"), dropping the JD keyword "tableau dashboard". The κ definition is specified by the build spec and was not changed; the effect is documented in EVALUATION_PROTOCOL §10.

**Open questions**
- `variants.yaml` must be reviewed by the team (names, gender/region assignment, college tiers, city sizes).
- Should κ be made robust to this context effect (e.g. chunking each line separately)? That would change the spec's κ definition, so it needs the authors' decision.

**Deviations introduced**: B-Fairness-1.

## P12.2 — Background questionnaire, inclusion/exclusion screening, participant flow

**Built**
- `recruitbot/study.py`: screening criteria IN1–IN6 / EX1–EX4 (copied from the ethics application; IN6 interview only), `evaluate_screening`, `BackgroundAnswers` (allowed values only, every field optional with "prefer not to say", no free text).
- API: `GET /api/study/screening-criteria`, `POST /api/study/screening` (ineligible → anonymous row in `data/eval/screening_log.csv`), `POST /api/sessions` accepts `study`, `consents`, `screening` (ineligible → 403), `POST /api/sessions/{sid}/background` (403 without consent; 422 for invalid values/extra fields; stored by participant ID only in `background.json`).
- Frontend study mode: participant ID + study → screening checklist (blocks enrolment) → consent with two optional boxes → optional background questionnaire → app; Home submits consents/screening and the background answers.
- `study_tools log-flow` (validated), `eval/participant_flow.py` (counts per stage and arm, dropout reasons, CONSORT diagram PDF/PNG), added to `make reproduce`.
- Docs: EVALUATION_PROTOCOL "Participants" section (criteria copied exactly), DATA_HANDLING, `data/eval/README.md`.

**Test results** — `test_p12_study.py` **10 passed**; frontend **17 passed** (incl. screening blocks enrolment, interview-only criterion hidden for the resume study, no consent before screening, background form only after consent and without free text); P7/P10/P12.2 API and tool tests pass together; fail-loudly test now covers `fairness_audit` and `participant_flow`.

**Deviations introduced**: B-Study-1.

## P12.3 — A-priori power planning and ANCOVA

**Built**
- `eval/power_planning.py` (no data needed; CSV, LaTeX, manifest; first step of `make reproduce`): reproduces the expected table exactly — ANCOVA d = 0.6 → 48/60, d = 0.8 → 28/35; Mann–Whitney d = 0.6 → 74/92; paired d_z = 0.5 → 56/62, d_z = 0.4 → 85/94; correlation r = 0.3 → 120, r = 0.4 → 66 (α = 0.05/4).
- `eval/stats.py`: `ancova()` (OLS + HC3, adjusted difference + CI, partial η², standardized effect, slopes-homogeneity and residual-normality checks, pre-declared Mann–Whitney-on-gains fallback reported alongside), `correlation_test()`, hypothesis types `ancova` and `correlation`, freeze rule (draft → refused; `--exploratory` → every output labelled "EXPLORATORY — hypotheses not frozen"); `eval.reproduce --exploratory` forwards it.
- `eval/interview_eval.py`: `participant_primary.csv` (session-1 baseline / session-4 final, human overall primary, D_comp secondary) and `formula_human_pairs.csv`.
- `config/hypotheses.yaml`: still **draft**, `n_primary: 4`, H3 is the ANCOVA on human-rated overall.

**Test results** — `test_p12_power_stats.py` **9 passed** (expected table exactly; n_primary consistency; ANCOVA equals statsmodels HC3 coefficient, p and CI; assumption failure triggers the labelled fallback; refusal while draft; frozen file runs unlabelled); `test_p9_eval.py` **23 passed** after updating for the freeze rule.

**Open question** — H4 (formula-vs-human correlation) was chosen as the 4th primary hypothesis so that n_primary matches the ethics application's α = 0.0125; the team must confirm or replace it before freezing.

**Deviations introduced**: B-Stats-1.

## P12.4 — Rating-packet de-identification

**Built**
- `eval/redaction.py`: contact-section PERSON names + exact re-occurrences anywhere, e-mails, phones, URLs, contact-section address lines → `[REDACTED]`; remaining name-token report; rendering to a new plain PDF (sections, bullets) with all metadata cleared and fixed dates.
- `study_tools make-rating-packets` now produces redacted PDFs, holds back files with a non-empty report, writes `redaction_report.csv`, `packet_key_full.csv` and the rating key to `KEY_do_not_share/`; new `mark-reviewed` releases a held-back file and logs the review; `make-answer-packets` redacts e-mails, phones, URLs and the participant's own name (companies/colleges kept).
- reportlab moved from a dev dependency to a runtime dependency (lock file updated).

**Test results** — `test_p12_redaction.py` **5 passed** (the addendum's case: name in contact section and summary redacted, name in a project title flagged and held back; no e-mail/phone/LinkedIn/address left in the PDF; PDF metadata empty; release via mark-reviewed; answers redacted, Infosys kept) and `test_p10_study_tools.py` **7 passed** (packet test updated: packets are always newly rendered PDFs).

**Finding during testing** — phone-number digit groups (e.g. "98765 43210") matched the 5-digit ZIP pattern, so the whole contact line was counted as an address; fixed by checking address cues only after e-mails/URLs/phones are removed.

**Deviations introduced**: B-Redaction-1.

## P12.5 — Release items

**Built**
- `LICENSE`: the official Apache-2.0 text (fetched from apache.org; licence chosen by the user). `NOTICE` (Apache convention) with copyright, the Llama attribution and Meta's notice line.
- `scripts/third_party_notices.py` → `THIRD_PARTY_NOTICES.md`: every model (7) and every direct runtime/eval dependency (40 Python, 14 npm) with exact version/revision, licence, link and **where the licence was verified** (model-card front matter at the pinned revision, package metadata, `ollama show --license` at the pinned digest). Nothing was assumed; 0 entries left "to verify". Llama 3 is listed under the Meta Llama 3 Community License; the full text is saved to `licenses/META_LLAMA_3_COMMUNITY_LICENSE.txt`.
- Attribution "Built with Meta Llama 3" — wording checked against the licence at the pinned digest (it prescribes exactly this phrase) — in the README, the frontend footer (small, always visible, `data-testid="llama-attribution"`), `NOTICE`, and the acknowledgments text in `docs/PAPER_TEXT_SNIPPETS.md`.
- `CITATION.cff` (authors Parth Sharma; Aarthy S. L.; S. P. Raja; placeholder repository URL; version 1.1.0 = the tag created at the end of P12; licence Apache-2.0).
- `docs/PAPER_TEXT_SNIPPETS.md`: acknowledgments and code-availability statement (placeholder URL/DOI; participant data not released and why).
- `docs/RELEASE_CHECKLIST.md`: gitleaks over the full history, untracked data/results, synthetic-only fixtures, lexicons/prompts included, licences/attribution, tests/coverage, frozen hypotheses, version tag, placeholders, optional Zenodo DOI.

**Test results** — frontend `app.test.tsx` (footer rendered by the app shell, outside the router and the study gate, so it is visible on every page) + all frontend tests: **18 passed**.

**Open questions**
- **GPL-licensed evaluation dependencies.** `pingouin` (GPL-3.0) and `krippendorff` (GPL-3.0-or-later) are imported only by `eval/` (ICC, Krippendorff's α), never by the application in `backend/recruitbot`. Distributing the Apache-2.0 source that imports them is commonly considered fine, but the authors should confirm this is acceptable (or swap them for permissively licensed implementations).
- `CITATION.cff` splits "Aarthy S. L." and "S. P. Raja" into given/family names as written; please confirm the intended name order.
- Replace the placeholder repository URL (and add a DOI) before publishing.

**Deviations introduced**: B-Release-1.

## P12.6 — Study-data export before automatic deletion, withdrawal

**Built**
- `recruitbot/study_export.py`: export of study sessions to `data/eval/interview_study/sessions/` or `data/eval/resume_study/sessions/` (session files unchanged except the participant's e-mail/phone/links, which are removed from the parse **and** from the LLM call log, where the ATS-advice prompt quotes the resume), atomic write via a temporary folder, read-back SHA-256 verification, `data/eval/export_log.csv`.
- API: export when the interview ends (on its own or via `/interview/end`) and when the SUS is submitted; failures are logged and reported without blocking the participant; a participant ID requires a study (422).
- Retention: a study session is deleted only after a verified export whose copy still matches its hash and whose live session has not changed since; otherwise it is kept with a warning (IDs only). Unreadable sessions are kept.
- `eval/withdrawal.py` + `study_tools withdraw --participant-id X [--dry-run]`: deletes live and exported sessions, every linked CSV row and file in `data/eval/` (participants, keys, ratings, packets incl. held-back ones, answer packets, SUS, assignments, export log, fairness resume if linked), replaces the flow rows with one `withdrawn` row, writes an ID+date receipt to `data/eval/withdrawals.csv`, and refuses after `study.analysis_lock_date` (exit code 3, nothing deleted). `study_tools export-session` runs the export by hand.
- Report page: for study sessions the "Delete my data" confirmation says that the study copy is not deleted and how to withdraw. Consent placeholder updated (study copy, withdrawal, lock date).

**Test results** — `test_p12_export.py` **11 passed** (contact stripped from parse and LLM log, other bytes unchanged, log row and hashes, resume-study destination, refusals, tamper/changed-session detection, retention keeps unexported/changed/unreadable study sessions and logs a warning, server-start sweep, SUS-triggered export, export failure reported; with the real models: export on natural interview end and on `/interview/end`, synthetic resume's e-mail present in the live log and absent from the export). A mutation check (retention guard disabled) made the three retention tests fail. `test_p12_withdrawal.py` **6 passed** (everything of one participant removed across all studies and packet folders, all other files byte-identical, same-stem file in another study kept, shared JD kept, flow row replaced and still valid, receipt ID+date only, dry run changes nothing, lock date refused after / allowed on the date, CLI exit codes 0/2/3). Frontend **20 passed** (new `report.test.tsx`).

**Open questions**
- Set `study.analysis_lock_date` and put the same date into the approved consent text.
- Should "Delete my data" in study mode also withdraw the participant (delete the export)? Currently it deletes only the working copy and points to withdrawal, so the lock-date rule stays in one place.

**Deviations introduced**: B-Export-1.

## P12.7 — Acceptance for Phase P12

**Verification run (2026-10-06)**
- `make coverage` (full backend suite incl. Ollama and model tests) → **352 passed** in 14 min 21 s. Coverage, each package gated separately at 85 %: `backend/recruitbot` **97.99 %**, `eval/` **92.13 %**. (A first run had 1 failure: Ollama's own llama runner crashed natively — `exit status 0xc0000409` in the Ollama server log, HTTP 500 — during `test_ollama_round_trip`; RecruitBot reported it as a structured provider error. The test passed alone and the full rerun passed; reported here, not hidden.)
- Frontend: **20 passed**; `tsc --noEmit` clean; production build succeeds.
- `make reproduce` without real data: `power_planning` runs (all 7 expected values reproduced: 48/60, 28/35, 74/92, 56/62, 85/94, 120, 66), then the pipeline stops with exit code 2 at the first missing data set. `fairness_audit` and `participant_flow` are in the pipeline and fail loudly on empty data (test).
- `gitleaks detect --log-opts=--all`: 21 commits, **no leaks found**. Tracked under `data/` and `results/`: only `data/sessions/.gitkeep`, `data/eval/README.md`, `data/eval/fairness/variants.yaml`, `results/.gitkeep`. All lexicons and prompts tracked; all test fixtures synthetic.
- `make coverage` now measures `backend/recruitbot` and `eval/` and fails if either is below 85 %; CI measures both.
- `docs/PAPER_DEVIATIONS.md` index regenerated from the headings (65 entries incl. B-Fairness-1, B-Study-1, B-Stats-1, B-Redaction-1, B-Release-1, B-Export-1).
- Tags (local only, not pushed): `v1.0.0` = end of the original build (P0–P11, commit 67ee04e); `v1.1.0` = end of P12.

**Acceptance checklist**
- [x] All new tests pass; coverage ≥ 85 % on `backend/recruitbot` (97.99 %) and `eval/` (92.13 %).
- [x] `fairness_audit`, `participant_flow`, `power_planning` run inside `make reproduce`; fairness and flow fail loudly without real data.
- [x] `power_planning` reproduces the expected table exactly (test).
- [x] `stats.py` refuses confirmatory analysis while hypotheses are draft (test).
- [x] Rating packets contain no contact details or contact-section names (test); flagged packets are held back.
- [x] Study sessions are never auto-deleted before a verified export (test); withdrawal works and respects the lock date (test).
- [x] `LICENSE` chosen by the user (Apache-2.0); `THIRD_PARTY_NOTICES.md`, `CITATION.cff`, Llama attribution and `docs/PAPER_TEXT_SNIPPETS.md` added.
- [x] `docs/EVALUATION_PROTOCOL.md`, `docs/DATA_HANDLING.md`, `docs/PAPER_DEVIATIONS.md` updated for every change.
- [x] `PROGRESS.md` updated, with the open questions below.

**Open questions for the authors (all of P12)**
1. **Hypotheses:** H4 (formula-vs-human correlation) was made the 4th primary hypothesis so that `n_primary = 4` matches the ethics application's α = 0.0125 — confirm or replace it, then freeze (`status: frozen`, `frozen_on`) before data collection.
2. **Fairness variants:** review `data/eval/fairness/variants.yaml` (names, gender/region assignment, college tiers, city sizes).
3. **κ context sensitivity:** name substitutions changed κ for one synthetic pair because `en_core_web_trf` noun chunking is context-sensitive. Keep the spec's κ definition (current) or make it per-line?
4. **Lock date:** set `study.analysis_lock_date` and state the same date in the approved consent text.
5. **"Delete my data" in study mode** deletes the working copy only and points to withdrawal; should it withdraw the participant instead?
6. **GPL evaluation dependencies:** `pingouin` (GPL-3.0) and `krippendorff` (GPL-3.0-or-later) are used only by `eval/`; confirm this is acceptable with the Apache-2.0 release or replace them.
7. **Citation:** confirm the given/family split of "Aarthy S. L." and "S. P. Raja" in `CITATION.cff`; replace the placeholder repository URL; optionally archive on Zenodo for a DOI.
8. **Consent text** is still a placeholder pending ethics approval (unchanged from P10).

---

# Phase P13 — Final changes (instructions given by the user in chat, 2026-10-06)

Items 13.1 hypotheses, 13.2 keyword coverage without contact/PERSON, 13.3 delete vs withdraw, 13.4 GPL-free
statistics; tag v1.2.0 at the end. All Section 1 rules of the build spec apply.

## P13.1 — Two primary hypotheses, power table at α = 0.025

**Built**
- `config/hypotheses.yaml` (still `status: draft`): primary = **H2** (recruiter ratings) and **H3** (ANCOVA on the human-rated overall score); `n_primary: 2`. H1 moved to secondary with `label: "endogenous by construction"` (also in its statement). H4 moved to secondary as a **validation result** (`test: validation_correlation`, `target: 0.5`).
- `eval/stats.py`: `validation_correlation()` — Spearman ρ with a 95% percentile-bootstrap CI (seeded), target comparison flags, **no p-value**, so it is never in the Holm set; status "estimated (validation; no significance test)"; per-hypothesis labels in the column `role_label`.
- `eval/make_paper_tables.py`: the hypotheses table shows the role (primary / secondary + label) and, for H4, the CI and the target.
- `eval/power_planning.py`: α = 0.05/2 = 0.025 from the hypotheses file; "to recruit" now = ceil(analysable / (1 − dropout)).
- Docs: EVALUATION_PROTOCOL §8 and §8c, PAPER_DEVIATIONS (B-Stats-1 annotated as superseded, new **B-Stats-2**), `docs/PROJECT_OVERVIEW.md` (moved from the repo root into `docs/` as the instructions name it; linked from the README).

**Test results** — `test_p12_power_stats.py` **13 passed** (all 7 expected values: ANCOVA d=0.6 → 41/52, d=0.8 → 24/30; Mann–Whitney d=0.6 → 63/79; paired d_z=0.5 → 47/53, d_z=0.4 → 72/80; correlation r=0.3 → 103, r=0.4 → 56; only H2/H3 primary; H1 label; validation estimate has a CI and no p-value, is reproducible and excluded from Holm); `test_p9_eval.py` **23 passed** (end-to-end stats run: primary set {H2, H3}, H1 labelled, H4 not in Holm).

**Finding (reported, not hidden).** With the previous recruitment rule (unrounded n ÷ (1 − dropout)) the table gives **51**, not the expected **52**, for ANCOVA d = 0.6 to recruit (40.56/0.8 = 50.70). 52 results from dividing the whole analysable number (41/0.8 = 51.25), and that rule reproduces all seven expected values, so it was adopted. Under it the superseded α = 0.0125 table would show 93 instead of 92 for Mann–Whitney d = 0.6 — the two ethics-table versions used different rounding conventions.

**Open questions**
- Confirm the recruitment rounding rule (whole analysable participants ÷ (1 − dropout)) and use the same rule and α = 0.025 in the ethics application.
- H4's bootstrap resamples answers, not participants (answers are nested in participants); keep, or switch to a participant-level bootstrap?

**Deviations introduced**: B-Stats-2.

## P13.2 — Keyword coverage without the contact section and without names

**Built**
- `stage3_ats/keywords.py`: `keyword_source_text()` — K_res (κ, K1–K4) is built from the resume (1) without the contact section, (2) without the candidate's name tokens anywhere and without e-mail/links/phones (exact string operations), (3) without PERSON entity text found by spaCy on that already name-free text (other people's names), keeping section-header lines. `candidate_name_tokens()` takes the contact-section PERSON entities, or the first contact line when it looks like a name. K3's resume titles also drop the name tokens.
- Docs: EVALUATION_PROTOCOL §10 (interpretation updated), PAPER_DEVIATIONS **B-ATS-6** (B-Fairness-1 finding marked resolved), PROJECT_OVERVIEW.

**Test results** — `test_p13_keywords.py` **5 passed**: unit tests for the masking order and the name fallback; with the real models, **all 72 names** of `variants.yaml` give exactly the same κ, K1–K4, A and K_res as the base name, both with the name only in the contact section and with the name repeated in the summary and the e-mail. `test_p12_fairness.py` now asserts **zero** name effect on κ and A across all 72 names (previously a reported finding). `test_p4_ats.py` and the fairness tests: 63 passed; API/eval/export/feedback tests: 70 passed.

**Found while testing (and fixed before commit)** — the first version removed the PERSON spans that the parser had found on the original text. With the name repeated in the summary, "Pooja Singh" still changed K_res: spaCy tagged the header "SUMMARY" as PERSON right before "Pooja Singh" but not before "Ananya Rao". Fix: remove the candidate's name by exact string matching first, and run the NER for other PERSON names only on the name-free text. A made-up name that the NER did not tag in the contact section exposed a second gap, fixed with the first-line fallback.

**Open question** — contact-section words (e.g. the city) no longer count as resume keywords; confirm this is acceptable.

**Deviations introduced**: B-ATS-6.

## P13.3 — Delete vs withdraw in study mode

**Built**
- API: `POST /api/sessions/{sid}/withdrawal-request` — study sessions only (409 otherwise); appends `participant_id,date` to `data/eval/withdrawal_requests.csv` and returns the lock date; deletes nothing. `GET /api/config` already carries `study.analysis_lock_date`.
- Report page: in study mode (session has a participant ID) two buttons, each with its own confirmation — **"Delete this working copy"** (unchanged deletion; the confirmation says the study copy stays) and **"Withdraw from the study"** (shows the participant ID, explains that the research team will delete all study data before the lock date — the date when configured — and records the request; a confirmation message appears and the button is disabled). Outside study mode the single "Delete my data" button is unchanged.
- `study_tools withdraw` removes a processed participant's request rows like their other rows (receipt stays).
- Docs: DATA_HANDLING, consent placeholder, EVALUATION_PROTOCOL, ARCHITECTURE, data/eval/README, PROJECT_OVERVIEW, PAPER_DEVIATIONS **B-Study-2**.

**Test results** — `test_p13_withdrawal_request.py` **4 passed** (request = ID + date only, nothing deleted — live session, export and export log unchanged; repeated requests recorded; 409 for non-study sessions, 404 unknown; working-copy deletion keeps the study copy; lock date in the config). `test_p12_withdrawal.py` **6 passed** (processed request row removed, others kept). Frontend `report.test.tsx` **6 passed** (single button outside study mode; two buttons in study mode; each has its own confirmation; withdrawal shows the ID and the lock date, sends only the request and never a DELETE; cancelling sends nothing); all frontend tests **24 passed**; TypeScript clean.

**Open question** — the team needs a routine for processing `withdrawal_requests.csv` (who checks it, how often).

**Deviations introduced**: B-Study-2.

## P13.4 — No GPL dependencies: own ICC and Krippendorff's alpha

**Built**
- `eval/reliability.py`: ICC(A,1) and ICC(A,k) (Shrout & Fleiss two-way random effects, absolute agreement) with the McGraw & Wong (1996) case-2A 95% CI; Krippendorff's α (nominal, ordinal, interval, ratio) from the coincidence matrix. `eval/stats.icc()` (used by ats_eval, interview_eval, llm_reliability) and `matching_eval` now use it.
- pingouin and krippendorff removed (`uv remove`; also from `check_env.py` and the manifest package list). `scripts/third_party_notices.py` gained an automatic copyleft scan of every Python distribution metadata file on disk (177: 165 installed incl. transitive + 12 vendored) and every npm `package.json` (277); `THIRD_PARTY_NOTICES.md` regenerated: **no strong-copyleft (GPL/AGPL) dependency**; one LGPL component reported by name (below).
- Reference data recorded **before** removal: `backend/tests/fixtures/reliability/synthetic_reliability_reference.json` — the 17 ICC and 1 α inputs that the existing synthetic eval fixtures produce, plus seeded cases and the two published examples, each with the old library output.
- Docs: REPRODUCIBILITY, PAPER_DEVIATIONS **B-Stats-3**, RELEASE_CHECKLIST, PROJECT_OVERVIEW.

**Test results** — `test_p13_reliability.py` **38 passed**: Shrout & Fleiss (1979) Table 2 (ICC(2,1) = .29, ICC(2,4) = .62 as printed; exact value 184/635 to 1e-12); Krippendorff (2011) examples (α = .743/.815/.849/.797 as printed; binary example exactly 2/21 = .095); an independent exact rational implementation of both statistics (agreement to 1e-12); the removed libraries' outputs on all existing fixtures and seeded data (ICC and α to 1e-6, CIs equal after pingouin's two-decimal rounding); edge cases; and a check that no GPL package is installed, declared, imported or reported by the copyleft scan. Eval tests (`test_p9_eval`, `test_p10_study_tools`, `test_p12_power_stats`): **43 passed**.

**Findings (reported, not hidden)**
- The 1e-6 tolerance cannot be applied to the published tables themselves, which print 2 (Shrout & Fleiss) or 3 (Krippendorff) decimals; they are matched at their printed precision, and 1e-6 is met against exact computation and the old library outputs.
- One existing fixture has every rating equal (0.55): the ICC is undefined (0/0). pingouin reported 0.9999999999999999 (floating-point noise); the new code reports NaN. `llm_reliability.py`'s "no variance" guard used `std() > 0`, which a float std of ~1e-17 passed; it now uses `nunique() > 1`.
- The full copyleft run (`make test`) found **autocommand** 2.2.2 (LGPLv3) vendored inside setuptools, which the first scan (via `importlib.metadata.distributions()`) saw only when setuptools' vendor folder happened to be on the path. The scan now reads every metadata file on disk, so the result no longer depends on imports; autocommand is reported as weak copyleft (not GPL; RecruitBot does not import it — checked).
- The copyleft scan found **pyphen** (via textstat, used by ATS criterion L4): GPL 2.0+/LGPL 2.1+/MPL 1.1 tri-licence. Its LICENSE file states the choice, so it is used under MPL 1.1; the en_US hyphenation dictionary it loads is BSD-style. Recorded as a hand-verified licence choice.

**Open question** — confirm that using pyphen under MPL 1.1 is acceptable for the Apache-2.0 release.

**Deviations introduced**: B-Stats-3.

## Phase P13 — Acceptance (2026-10-06)

**Verification**
- `make test`: **433 backend + 24 frontend tests passed, 0 skipped** (final run, after the fixes below).
- `make coverage`: **428 passed**; coverage `backend/recruitbot` **98 %**, `eval/` **93 %** (each gated at 85 %). This run preceded the last two small fixes (Ollama retry, un-skipped test), which only add tested code.
- `make reproduce` (study folder `data/eval`): power planning runs, then the pipeline stops with exit code 2 at the missing NER data.
- `gitleaks detect --log-opts=--all`: **no leaks found**. Tracked under `data/` and `results/`: only the lexicons and the documented placeholders.
- Licences: no strong-copyleft (GPL/AGPL) dependency remains; one LGPL component (autocommand, vendored in setuptools, not imported) and two licence choices (pyphen under MPL 1.1, text-unidecode under the Artistic License) are reported by name in `THIRD_PARTY_NOTICES.md`.
- Version 1.2.0 (pyproject, API, frontend package, CITATION.cff); deviations index regenerated (70 entries); tag **v1.2.0** (local only).

**Found during acceptance (fixed, not hidden)**
1. The copyleft scan depended on what was importable and missed the vendored LGPL `autocommand` outside the test process → now reads every metadata file on disk (B-Stats-3).
2. Installing the Kaggle CLI (needed for P14 downloads) brought in `text-unidecode` (GPL or Artistic) → verified as a licence choice, used under the Artistic License.
3. Ollama's model runner crashed twice during full runs (exit status 0xc0000409, HTTP 500) → one retry after an Ollama 5xx, logged per call (B-LLM-4). After the second crash the Ollama app had exited; the server was restarted directly (`ollama serve`, still version 0.12.0 — a pending app update was deliberately not applied, because the version is recorded in every manifest).
4. Downloading the P14 public data into `data/eval/public/` made the "reproduce fails loudly on the empty study folder" test skip itself → the test now ignores `public/`, and runs again.
5. Phase 13 commits interleave with the first Phase 14 commits (the P14 analysis plan had to be committed before any data was downloaded); tag v1.2.0 therefore also contains the P14 plan and pipeline code, but no P14 results.

**Open questions (Phase 13)**
- Confirm the recruitment rounding rule and α = 0.025 in the ethics application (13.1); H4's bootstrap is over answers, not participants.
- Contact-section words (e.g. the city) no longer count as resume keywords (13.2).
- A routine for processing `data/eval/withdrawal_requests.csv` (13.3).
- pyphen used under MPL 1.1 (13.4).

---

# Phase P14 — Fully automated public-data evaluation (instructions given by the user in chat)

**Order of work (verifiable in git):** analysis plan committed before any download (`1bb6092`, RNG clarification `39e79e2`) → pipeline code committed before any selection on real data (`d9b034a`) → download → selection → full run on a clean tree → results file.

**Data** (`data/eval/public/`, git-ignored; `SOURCE.md` with licence, version = Kaggle id + last-updated date, download date, SHA-256 of all 2,486 files):
- Resumes: Kaggle "Resume Dataset" (snehaanbhawal), 2,484 PDFs, CC0 (page and API metadata) — scraped LiveCareer example resumes; upstream rights not verifiable (disclosed).
- Job postings: EMSCAD (Kaggle mirror shivamb), CC0 — original site unreachable on 2026-10-06 (disclosed).
- NER: **not run** — DataTurks licence "Unknown"; MIT alternatives document neither human annotation nor source. The author delegated these three decisions; they are recorded in the plan and B-Public-1.
- The author's Kaggle token is stored by the author in `~/.kaggle/access_token` (I created only the empty folder; I did not write the token). The token was pasted into the chat once — **it should be regenerated on Kaggle**.

**Built** — `eval/public_data.py` (download via Kaggle CLI, SHA-256 `SOURCE.md`, plan-exact eligibility / JD selection / pools / fairness sample, harness layout), `eval/latency_eval.py`, `eval/results_for_paper.py`, `NOT_RUN.yaml` handling in `reproduce`, ablations' not-run path, fairness `source=public` / `pairs.csv` / `settings.yaml`, `make reproduce DATA=...`.

**Selection** — 2,479 of 2,484 resumes eligible (4 without resume units, 1 invalid PDF text); 30 JDs (5 × 6 categories, no shortfall); 600 pool pairs over 527 resumes; fairness 60 resumes × 5 own-category JDs.

**Run `20261006T203526Z-aacd183d`** (clean commit `8c40c11`, all 15 manifests; 13 h on the laptop, 02:05–15:09 — fairness audit 7.6 h, latency 3.5 h). Key results (all with file paths and sentences in `RESULTS_FOR_PAPER.md`, 75 numbered rows):
- Matching nDCG@5: M 0.514 [0.418, 0.609], M_weighted 0.539, TF-IDF 0.438, BM25 0.441, e5 0.453, bge 0.447 — M highest on average, CIs overlap.
- Ablation M_weighted − M: nDCG@5 +0.025 [−0.013, 0.061], p = 0.06; per-JD Spearman +0.024 [0.007, 0.043], p = 0.01.
- Sensitivity: Kendall τ vs default ≥ 0.94 for α, λ, β; τ moves only the gap lists (Jaccard down to 0.44); **no pair reached "high" readiness under any γ** (finding).
- Fairness: names not applicable for every resume (anonymous example resumes; none inserted); Tier-1 college lowers A by 0.096 [0.074, 0.119] (Holm p = 0.0007) and raises κ by 0.0016; location and gap effects not significant after Holm; no readiness flip.
- Latency medians: parse 1.7 s, match 1.7 s, ATS rules 4.9 s, ATS with local-LLM advice 141 s, interview pool building 104 s (hardware in the manifest).
- Not run, with reasons in the results: NER, resume study, interview study, LLM reliability, SUS, participant flow, hypothesis tests, interview parts of the ablations, fairness interview stage, Stage 5 latency.

**Found and fixed during P14 (not hidden)**
- A first full run was aborted: I edited a console print in `eval/reproduce.py` while it ran, so its manifests recorded `-dirty`. Restarted on a clean tree; results of the two runs are byte-identical where both finished (determinism check). The aborted folder is marked `_ABORTED_dirty_tree`.
- Results-generator bugs caught by tests before use: a non-f-string placeholder, unformatted CIs, a missing signed-mean row for Holm-significant fairness effects.
- The fail-loudly reproduce test had started to skip itself because of `data/eval/public/` (fixed in P13 acceptance).

**Open questions for the authors**
1. The title→category table admits loosely related postings (e.g. "Cleaning Consultant", a banking-recruiter posting); a stricter table would need a new plan before any rerun.
2. No pair reached "high readiness" (CRI > 0.75) — discuss the threshold's calibration on real resumes, or report as is.
3. College names enter the keyword set (Tier-1 substitution changes A and κ significantly, by small amounts) — decide whether education-section ORG names should be excluded from K_res (like names in P13.2).
4. Regenerate the Kaggle token.

**Final verification (2026-10-07)** — `make lint` clean; `make test`: **434 backend + 24 frontend passed**, 0 skipped; `make coverage`: `backend/recruitbot` **98 %**, `eval/` **93 %**; `gitleaks detect --log-opts=--all`: no leaks; no public data tracked (`git ls-files data results` lists only placeholders and lexicons).

**Deviations introduced**: B-Public-1 (plan: no deviations; execution notes recorded in the plan).

## Phase P14b — Additions to run 20261006T203526Z-aacd183d (requested after the results were seen)

Plan section added and committed first (`964b7e2`); code committed before computing (`84d42b0`); all planned
consistency checks passed (see the plan's execution note). New rows 76–103 in `RESULTS_FOR_PAPER.md`.
- Random ranking: expected nDCG@1/3/5 = 0.250 (simulation 0.251/0.250/0.251); M (0.514 nDCG@5) is about twice random.
- M vs baselines (per JD, Holm over 8 comparisons): M is higher on average than TF-IDF, BM25, e5 and bge (+0.06 to +0.08 nDCG@5), but **no difference is significant after Holm** (smallest Holm p = 0.127).
- CRI: max 0.521 over 600 pairs (M max 0.580, A max 56.2); exceeding 0.75 would need A ≥ 95.8 even at the largest M — the threshold is out of reach for these resumes.
- College effect: 250 of 2,655 college pairs changed (9.4%). Institution words enter the keyword set (e.g. 'technology' 127 pairs, 'indian institute' 83): K1/K2 (κ) rise in 81% of changed pairs, but K4 (matched keywords found in bullets) falls in 78%, which drives the drop in A; no section detection changed. The largest change (−9.17, 'Solano College' → 'Lovely Professional University') came from the keyword 'assembly', part of neither name, dropping out — consistent with the context-sensitive noun chunking seen in P12.1.

**Verification (kept minimal at the author's request to save credits):** P14b unit and model tests (`test_p14b_additions.py`, 5 passed) and the generator tests pass; lint clean. **The full `make test` / `make coverage` gate was not re-run after P14b** (last full gate: end of Phase P14, all green).

**Open question** — the K4 effect (keywords from the education section count as matched but not "in bullets") suggests excluding education-section institution names from K_res, like names in P13.2; this would change A for all resumes and needs the authors' decision and a new run.

## Phase P15 — Second revision (IC-2026-08-0123.R1)

Plan committed first (`5541b44`); code (`80287bd`, tests passing); run `20261208T061358Z-a9fef9cf` via `make paper` (clean tree, exit 0). New sections P15-1 to P15-6 in `RESULTS_FOR_PAPER.md`; generated `docs/P15_METHODS_DETAILS.md`, `docs/PUBLIC_RELEASE_REPORT.md`, `eval/selections/*.csv` (IDs only).
- Benchmark: 21 of 24 categories, 210 postings, 4,200 pairs. nDCG@5: M 0.482, M_weighted 0.487, bge 0.480, e5 0.451, TF-IDF 0.443, BM25 0.430.
- M vs baselines (Holm over 8): nDCG@5 significant vs BM25 only (p_holm 0.012); Spearman significant vs TF-IDF, BM25, e5; not vs bge on either metric. Effect sizes small (d_z ≤ 0.34).
- Ablation M_weighted − M: Holm p 0.047 for nDCG@1 and Spearman, not for nDCG@3/5.
- Power: 80% power at α = 0.05/8 needs d_z ≥ 0.27 with 210 postings (min detectable nDCG@5 difference ≈ 0.05-0.07).
- Fairness extension: no readiness flips for any attribute; small but Holm-significant shifts in A/κ/CRI for inserted names (mean A +0.75, CRI +0.003); gender terms and age proxy: no significant change; indirect proxies found in only 15 of 600 pairs (no change).
- CRI: max 0.596 over 4,200 pairs; 0.75 is at the 100th percentile (no pair exceeds it).
- Unique-resume pools not possible; release report: gitleaks clean (46 commits), 0 data files ever committed; must-change items listed.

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

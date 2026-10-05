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

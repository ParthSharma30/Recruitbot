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

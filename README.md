# RecruitBot

[![ci](https://github.com/mainyahakarajahoon/recruitbot/actions/workflows/ci.yml/badge.svg)](https://github.com/mainyahakarajahoon/recruitbot/actions/workflows/ci.yml)

RecruitBot is a five-stage NLP pipeline for resume evaluation and adaptive mock interviews, plus the evaluation
and study harness that produces every number reported in the accompanying paper.

| Stage | What it does | Main output |
|---|---|---|
| 1. Resume Parser | PDF/DOCX text, TSR header detection, entities (spaCy `en_core_web_trf` + entity ruler), bullets, experience entries | `ParsedResume` (R) |
| 2. Semantic Job Matcher | all-mpnet-base-v2 clause matching, Match score M, WSGS gap list | `MatchResult` (M) |
| 3. ATS Score Simulator | 18 rule criteria, ATS score A, keyword coverage κ, validated LLM advice, CRI | `ATSResult` (A) |
| 4. Adaptive Mock Interview | question pools, Algorithm 1 with WSGS-triggered follow-ups, LangChain memory, FAISS | `Question` (q_t) |
| 5. Feedback Engine | STAR spans (verbatim-validated), SCS, D_str/D_rel/D_spc/D_con/D_comp, reference answer, BERTScore, explanation | `FeedbackResult` (f) |

All scores are deterministic formulas; the LLM only extracts STAR spans, writes explanations/advice, and
generates questions and reference answers — and its output is validated, never trusted blindly.

**Local/offline by default.** Everything runs on this computer with a local Llama 3 model served by Ollama. The
OpenAI model is used only when an `OPENAI_API_KEY` is configured **and** the user explicitly enables it for a
session. This software offers no formal privacy guarantee; see [docs/DATA_HANDLING.md](docs/DATA_HANDLING.md).

## Requirements

- Python 3.11, [uv](https://docs.astral.sh/uv/) 0.9+, Node.js 20+, Git
- [Ollama](https://ollama.com) running locally (`ollama serve` or the Ollama app)
- GNU make (on Windows: MinGW `mingw32-make`, see [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md))
- About 12 GB of disk for models; 16 GB RAM recommended

## Quick start

```bash
git clone https://github.com/mainyahakarajahoon/recruitbot.git && cd recruitbot
make setup        # locked Python deps, models (spaCy, embeddings, roberta-large, e5, bge, Llama 3), frontend, git hooks
make check-env    # PASS/FAIL for Python, every package, spaCy model, Ollama, Llama model
make test         # backend (unit, property, integration with Ollama) + frontend component tests
make run          # backend http://127.0.0.1:8000 + frontend http://127.0.0.1:5173
```

Open http://127.0.0.1:5173, upload a resume (PDF/DOCX), paste a job description, and click **Analyze**. Add
`?study=1` to the URL for study mode (participant ID, consent screen, SUS questionnaire).

Other targets: `make test-fast` (no Ollama/models), `make coverage`, `make lint`, `make reproduce`.

## Evaluation (paper numbers)

Real study data goes in `data/eval/` (git-ignored; formats in [data/eval/README.md](data/eval/README.md)).

```bash
make reproduce    # reruns every analysis under one run_id -> results/{run_id}/ (tables, figures, manifests)
```

Public-data evaluation (Phase P14, no human data needed): `python -m eval.public_data download` (Kaggle token
required), `python -m eval.public_data prepare`, then `make reproduce DATA=data/eval/public`; the numbers the paper
may use are in [RESULTS_FOR_PAPER.md](RESULTS_FOR_PAPER.md).

Every script fails loudly when its data is missing; nothing is estimated or filled in. Each output carries a
provenance line (run_id, git commit, config hash) and each run a `manifest.json` with input-file SHA-256 hashes,
package versions, model identifiers (incl. the Ollama digest) and hardware. Procedures:
[docs/EVALUATION_PROTOCOL.md](docs/EVALUATION_PROTOCOL.md). Study tooling: `python -m eval.study_tools --help`.

## Documentation

- [docs/PROJECT_OVERVIEW.md](docs/PROJECT_OVERVIEW.md) — the whole project end to end, in one document
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — components, data flow, contracts
- [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) — pinned versions, models, seeds, `make reproduce`
- [docs/DATA_HANDLING.md](docs/DATA_HANDLING.md) — what is stored, where, for how long, what is transmitted
- [docs/EVALUATION_PROTOCOL.md](docs/EVALUATION_PROTOCOL.md) — every evaluation procedure in plain language
- [docs/ANNOTATION_GUIDE.md](docs/ANNOTATION_GUIDE.md) — NER and section annotation, rating instructions
- [docs/PAPER_DEVIATIONS.md](docs/PAPER_DEVIATIONS.md) — every difference between the paper and this code
- [docs/PAPER_TEXT_SNIPPETS.md](docs/PAPER_TEXT_SNIPPETS.md) — acknowledgments and code-availability text for the paper
- [docs/RELEASE_CHECKLIST.md](docs/RELEASE_CHECKLIST.md) — checks before publishing a release
- [PROGRESS.md](PROGRESS.md) — build log per phase; [RECRUITBOT_BUILD_SPEC.md](RECRUITBOT_BUILD_SPEC.md) and
  [RECRUITBOT_ADDENDUM_SPEC.md](RECRUITBOT_ADDENDUM_SPEC.md) — specification

## Repository layout

```
config/       default.yaml (every parameter), hypotheses.yaml (pre-declared hypotheses)
data/         lexicons/ (curated), sessions/ (runtime, git-ignored), eval/ (real study data, git-ignored)
prompts/      every LLM prompt as a versioned file (+ variants/ for robustness tests)
backend/      recruitbot/ (stages 1–5, LLM layer, API) and tests/ (the only place synthetic fixtures live)
eval/         evaluation and study harness
frontend/     React 18 + Vite + TypeScript + Tailwind
scripts/      check_env.py, download_models.py, run_dev.py, build_degree_patterns.py, third_party_notices.py
licenses/     third-party licence texts (Meta Llama 3 Community License)
results/      generated by the harness only (git-ignored)
```

## Licence, attribution and citation

**Built with Meta Llama 3.** Meta Llama 3 is licensed under the Meta Llama 3 Community License, Copyright © Meta
Platforms, Inc. All Rights Reserved ([licenses/META_LLAMA_3_COMMUNITY_LICENSE.txt](licenses/META_LLAMA_3_COMMUNITY_LICENSE.txt)).
The model weights are not part of this repository; `make setup` pulls them through Ollama.

RecruitBot is released under the [Apache License 2.0](LICENSE); see also [NOTICE](NOTICE). Models and packages used
by RecruitBot keep their own licences, listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) (regenerate with
`uv run python scripts/third_party_notices.py`). To cite this software, use [CITATION.cff](CITATION.cff).

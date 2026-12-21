# Commit map (history edits of 2026-12-21)

Before the repository was published, its history was edited in two ways: (1) a tool-attribution trailer line was
removed from every commit message; (2) two internal build-specification documents (`RECRUITBOT_BUILD_SPEC.md`,
`RECRUITBOT_ADDENDUM_SPEC.md`) were removed from every commit. **No other file changed**: for each pair below,
`git diff --name-only <old> <new>` lists at most those two files (checked for all 48 pairs when the map was made).
Commit IDs changed.

Result manifests (`results/<run_id>/*/manifest.json`), `RESULTS_FOR_PAPER.md`, `PROGRESS.md` and the analysis plans
quote the **old** IDs, as recorded at the time. Use this table to find the corresponding commit. The code, configuration
and evaluation files of each new commit are identical to those of the old commit.

| Old commit | New commit | Subject |
|---|---|---|
| `1027a2ae1d37` | `c88d73de350d` | phase-0: repo skeleton, gitignore, secret scan, Makefile, lock file, check_env, CI (tes... |
| `5d5aedd0ebae` | `6ec07af56b43` | phase-1: schemas, config loader, LLM provider layer, prompt registry, call logging (tes... |
| `bc29a67cc32c` | `0eaddf17540e` | phase-2: stage 1 resume parser + lexicons (tests passing) |
| `dfa1ee0ff04b` | `7df8d8ebf6ca` | chore: force LF line endings in writers |
| `8d7a6aacef5c` | `7e1b03b2456b` | phase-3: semantic matcher + WSGS (tests passing) |
| `f29752d5f23f` | `24c43450bdae` | phase-4: ATS simulator, 18 criteria, advice validation, CRI (tests passing) |
| `12e6ce84fd50` | `8f37dacfa046` | phase-4: full-suite result and lint fixes |
| `083d0b040909` | `156bc652f054` | phase-5: adaptive interview, Algorithm 1 with guards, ConversationChain memory, FAISS (... |
| `b9c07d892c9c` | `311273f267a2` | phase-6: feedback engine, SCS and dimensions, reference answer, BERTScore, validated ex... |
| `4ae99135f1f0` | `13e24662612d` | phase-7: API, session store, retention, delete, offline network-block test, log hygiene... |
| `1c4338ec7166` | `f8abf102b92b` | phase-8: React frontend (5 pages, study mode), make run, end-to-end run with screenshot... |
| `188f4675ab95` | `f2c9b061f6d2` | phase-9: evaluation and study harness (15.1-15.9), manifests, provenance, fail-loudly g... |
| `29dcfc0f4f72` | `48b293a96df5` | phase-10: study tools (assignment, blinded rating/answer packets, annotation export/imp... |
| `c68c1e1c6bb8` | `e6318a81b3dc` | phase-11: docs (README, architecture, reproducibility, data handling, evaluation protoc... |
| `67ee04e6f6f1` | `eae18ef649fa` | docs: gitleaks history scan clean (final checklist complete) |
| `cb6e6a4a5b8e` | `992c9a448725` | phase-12.1: counterfactual fairness audit, parse_text entry point, variants file (tests... |
| `3f429c9580b7` | `ca79b9050198` | phase-12.2: screening, consent options, background questionnaire, participant flow + CO... |
| `878d90759477` | `b2a4e24dc68b` | phase-12.3: a-priori power planning, ANCOVA primary analysis, hypotheses freeze rule (t... |
| `1b7b193c1c82` | `c4b36bdf8c2b` | phase-12.4: rating-packet de-identification, redacted PDF rendering, hold-back + mark-r... |
| `d2c08d9c817b` | `d403b4afd319` | phase-12.5: LICENSE (Apache-2.0), NOTICE, third-party notices, Llama attribution, CITAT... |
| `7bee63f0c68c` | `89a15ad471e5` | phase-12.6: study-data export before auto-delete (contact-stripped, SHA-256 verified, e... |
| `f3aeadf3ccca` | `502529a05500` | phase-12.7: acceptance - 352 backend + 20 frontend tests passing, coverage 97.99% (recr... |
| `15adeb2fda8f` | `938f8398b461` | release: version 1.1.0 (pyproject, API, frontend package) |
| `0ff0ac90438b` | `721af8199339` | docs: PROJECT_OVERVIEW.md - end-to-end description of the project |
| `3a058a306d2d` | `3a74bb736012` | phase-13.1: only H2 and H3 primary (n_primary 2), H1 endogenous, H4 validation estimate... |
| `8dcb16376fba` | `8bacec6053fb` | phase-13.2: K_res without contact section, candidate name, contact details and PERSON t... |
| `6f8568b51fc9` | `1d6197c6c7af` | phase-13.3: study mode separates 'Delete this working copy' from 'Withdraw from the stu... |
| `587752ccadb5` | `58bdf6690131` | phase-13.4: remove GPL pingouin and krippendorff; own ICC(A,1)/ICC(A,k) and Krippendorf... |
| `1bb6092f9c88` | `8ce30c1e2df6` | phase-14.0: analysis plan for the public-data evaluation, fixed before any data was dow... |
| `39e79e28e5cb` | `259b6aa0e5c6` | phase-14.0: analysis plan clarification (exact RNG use), still before any data was down... |
| `ddc3771425b2` | `42a0bffb353a` | phase-13.4 fix: deterministic copyleft scan reads every metadata file (vendored LGPL au... |
| `d9b034adb69f` | `adc327c3d926` | phase-14.1: public-data pipeline code (download + SHA-256 SOURCE.md, plan-exact selecti... |
| `42a2ddf87d45` | `b9e33026639f` | phase-13.4 fix: record text-unidecode (Kaggle CLI dependency) as a verified GPL-or-Arti... |
| `b1d8f3fd1943` | `f9a6d354ff8d` | phase-13 acceptance fixes: one retry after an Ollama 5xx (runner crash), recorded per c... |
| `3e23513ed5c5` | `1b5fc1077a9a` | phase-13: acceptance - make test 433+24 passed, coverage 98%/93%, reproduce fails loudl... |
| `8c40c11e1304` | `78361e6e31c7` | phase-14.2: RESULTS_FOR_PAPER generator (every number read from results files, with pat... |
| `15be73d9d527` | `b85f703ffd9d` | phase-14.3: results generator reports Holm-adjusted fairness p-values and full hardware... |
| `3560cbe8408e` | `f01efde5dacd` | phase-14.3: results generator formats ablation CIs, wording fix (tests passing) |
| `170478ea94b4` | `ee693b232131` | phase-14.3: results generator lists every fairness level significant after Holm with si... |
| `b9b19279a323` | `818ee15f2d9d` | phase-14.4: RESULTS_FOR_PAPER.md from run 20261006T203526Z-aacd183d; plan execution rec... |
| `d1b25f844ceb` | `f8f9e48dc1c7` | phase-14: complete - final gate (lint, 434+24 tests, coverage 98%/93%, gitleaks clean) |
| `964b7e29bb67` | `fa7f3b5794e8` | phase-14b.0: plan additions after first run (random baseline, paired comparisons, colle... |
| `84d42b0aec43` | `10f21009494f` | phase-14b.1: random-ranking baseline + paired comparisons in matching_eval (and matchin... |
| `0742f751707f` | `1be4f9723343` | phase-14b: additions to run 20261006T203526Z-aacd183d - random baseline, paired compari... |
| `5541b44b2b68` | `8c10264d5a11` | phase-15.0: analysis plan for the second revision, fixed before any P15 analysis |
| `80287bd79cfe` | `f01d4d82c3e5` | phase-15.1: second-revision code - larger benchmark + unique pools, revision statistics... |
| `1ae0a8c9a305` | `be6549f7a001` | phase-15: second-revision results - run 20261208T061358Z-a9fef9cf (larger benchmark, co... |
| `c0db5def23b4` | `90c9534ef911` | release: public repository URL in CITATION.cff, README (clone line, CI badge) and paper... |

Commits made after these edits are not in the table.

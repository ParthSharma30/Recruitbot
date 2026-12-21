# Commit map (history rewrite of 2026-12-21)

Before the repository was published, the commit messages were edited to remove a tool-attribution trailer line
(`git filter-branch --msg-filter`). **No file content changed**: every commit has exactly the same tree (snapshot)
as before, so the old and new commits below are content-identical. Commit IDs, however, changed.

Result manifests (`results/<run_id>/*/manifest.json`), `RESULTS_FOR_PAPER.md`, `PROGRESS.md` and the analysis plans
quote the **old** IDs, as recorded at the time. Use this table to find the corresponding commit; check with
`git rev-parse <new>^{tree}`, which must equal the tree column.

| Old commit | New commit | Tree (unchanged) | Subject |
|---|---|---|---|
| `1027a2ae1d37` | `9a0461fe72a8` | `2b07fc4d4c5a` | phase-0: repo skeleton, gitignore, secret scan, Makefile, lock file, check_env, CI (tes... |
| `5d5aedd0ebae` | `e92877b5c3f3` | `a2cc549e9d0f` | phase-1: schemas, config loader, LLM provider layer, prompt registry, call logging (tes... |
| `bc29a67cc32c` | `68ccd5a84465` | `5c2a40f9b47e` | phase-2: stage 1 resume parser + lexicons (tests passing) |
| `dfa1ee0ff04b` | `2aea44d7ceab` | `59a35be462f2` | chore: force LF line endings in writers |
| `8d7a6aacef5c` | `a301ee1a98d3` | `f491bc89521c` | phase-3: semantic matcher + WSGS (tests passing) |
| `f29752d5f23f` | `9185ede89988` | `6b6966f9d386` | phase-4: ATS simulator, 18 criteria, advice validation, CRI (tests passing) |
| `12e6ce84fd50` | `d77dc5a989f1` | `9b1b58a9813b` | phase-4: full-suite result and lint fixes |
| `083d0b040909` | `3875d9d93950` | `1383ae506ec6` | phase-5: adaptive interview, Algorithm 1 with guards, ConversationChain memory, FAISS (... |
| `b9c07d892c9c` | `3e95eb6497c8` | `49c97827597d` | phase-6: feedback engine, SCS and dimensions, reference answer, BERTScore, validated ex... |
| `4ae99135f1f0` | `c908579b9c92` | `b724b953d9cb` | phase-7: API, session store, retention, delete, offline network-block test, log hygiene... |
| `1c4338ec7166` | `f20af2505502` | `32c4a1a49fb0` | phase-8: React frontend (5 pages, study mode), make run, end-to-end run with screenshot... |
| `188f4675ab95` | `1fab04474f3c` | `d1f624e2365e` | phase-9: evaluation and study harness (15.1-15.9), manifests, provenance, fail-loudly g... |
| `29dcfc0f4f72` | `0a2330e6cb8f` | `6479e3aaea29` | phase-10: study tools (assignment, blinded rating/answer packets, annotation export/imp... |
| `c68c1e1c6bb8` | `5350946d5e55` | `1ddc01f5a7df` | phase-11: docs (README, architecture, reproducibility, data handling, evaluation protoc... |
| `67ee04e6f6f1` | `6a56362828bb` | `ffe8ce79c0d2` | docs: gitleaks history scan clean (final checklist complete) |
| `cb6e6a4a5b8e` | `b9a3680135e5` | `62eb781ff57c` | phase-12.1: counterfactual fairness audit, parse_text entry point, variants file (tests... |
| `3f429c9580b7` | `9c01486cfae3` | `76c6b8904f5f` | phase-12.2: screening, consent options, background questionnaire, participant flow + CO... |
| `878d90759477` | `358033583c33` | `ec889f637e2f` | phase-12.3: a-priori power planning, ANCOVA primary analysis, hypotheses freeze rule (t... |
| `1b7b193c1c82` | `36f2d41b5071` | `061cd7343f33` | phase-12.4: rating-packet de-identification, redacted PDF rendering, hold-back + mark-r... |
| `d2c08d9c817b` | `7bb2d85223d6` | `dc34e1d3962f` | phase-12.5: LICENSE (Apache-2.0), NOTICE, third-party notices, Llama attribution, CITAT... |
| `7bee63f0c68c` | `cd4f8458cc6d` | `ded9c6604756` | phase-12.6: study-data export before auto-delete (contact-stripped, SHA-256 verified, e... |
| `f3aeadf3ccca` | `f2e6bddcbad6` | `70ac8827c999` | phase-12.7: acceptance - 352 backend + 20 frontend tests passing, coverage 97.99% (recr... |
| `15adeb2fda8f` | `c36baf7e9550` | `b45772478dd6` | release: version 1.1.0 (pyproject, API, frontend package) |
| `0ff0ac90438b` | `4f2bce08808d` | `e4d8d10b1b0e` | docs: PROJECT_OVERVIEW.md - end-to-end description of the project |
| `3a058a306d2d` | `83d9319a4c9d` | `32ea1642fd68` | phase-13.1: only H2 and H3 primary (n_primary 2), H1 endogenous, H4 validation estimate... |
| `8dcb16376fba` | `de660c2c7906` | `f4becfa51d6f` | phase-13.2: K_res without contact section, candidate name, contact details and PERSON t... |
| `6f8568b51fc9` | `0a9e39053c92` | `77afc9afca1f` | phase-13.3: study mode separates 'Delete this working copy' from 'Withdraw from the stu... |
| `587752ccadb5` | `353d5862ec8b` | `0541e3e2b3eb` | phase-13.4: remove GPL pingouin and krippendorff; own ICC(A,1)/ICC(A,k) and Krippendorf... |
| `1bb6092f9c88` | `930dc3fdd903` | `a41a14689f2e` | phase-14.0: analysis plan for the public-data evaluation, fixed before any data was dow... |
| `39e79e28e5cb` | `f31e5b61e972` | `e9b5998743d1` | phase-14.0: analysis plan clarification (exact RNG use), still before any data was down... |
| `ddc3771425b2` | `7d77cf2317b0` | `a7d53a66077e` | phase-13.4 fix: deterministic copyleft scan reads every metadata file (vendored LGPL au... |
| `d9b034adb69f` | `2c0be7f26d08` | `5de509325686` | phase-14.1: public-data pipeline code (download + SHA-256 SOURCE.md, plan-exact selecti... |
| `42a2ddf87d45` | `3a148be730e6` | `a7421e329243` | phase-13.4 fix: record text-unidecode (Kaggle CLI dependency) as a verified GPL-or-Arti... |
| `b1d8f3fd1943` | `0c548491860f` | `0ced63b25f42` | phase-13 acceptance fixes: one retry after an Ollama 5xx (runner crash), recorded per c... |
| `3e23513ed5c5` | `3dbe7cf18d04` | `31720a54620c` | phase-13: acceptance - make test 433+24 passed, coverage 98%/93%, reproduce fails loudl... |
| `8c40c11e1304` | `27dd810aa886` | `708e74f1efde` | phase-14.2: RESULTS_FOR_PAPER generator (every number read from results files, with pat... |
| `15be73d9d527` | `21f3567a5766` | `61e589e03ffe` | phase-14.3: results generator reports Holm-adjusted fairness p-values and full hardware... |
| `3560cbe8408e` | `5b40f0a73b93` | `a837466535d5` | phase-14.3: results generator formats ablation CIs, wording fix (tests passing) |
| `170478ea94b4` | `b4432a8fb9a7` | `6453bc3a0880` | phase-14.3: results generator lists every fairness level significant after Holm with si... |
| `b9b19279a323` | `30b0cb120f12` | `2f2d4b1d312f` | phase-14.4: RESULTS_FOR_PAPER.md from run 20261006T203526Z-aacd183d; plan execution rec... |
| `d1b25f844ceb` | `b30702a4cc3e` | `080faa4d5f51` | phase-14: complete - final gate (lint, 434+24 tests, coverage 98%/93%, gitleaks clean) |
| `964b7e29bb67` | `9ddaea9eb19b` | `9f7464fc5405` | phase-14b.0: plan additions after first run (random baseline, paired comparisons, colle... |
| `84d42b0aec43` | `f0bc671af170` | `eb5ec094f6fb` | phase-14b.1: random-ranking baseline + paired comparisons in matching_eval (and matchin... |
| `0742f751707f` | `703464076e75` | `77f6a730465b` | phase-14b: additions to run 20261006T203526Z-aacd183d - random baseline, paired compari... |
| `5541b44b2b68` | `cc4d698edf3a` | `571cc4aa8d69` | phase-15.0: analysis plan for the second revision, fixed before any P15 analysis |
| `80287bd79cfe` | `5f036178b0ce` | `b3b3bb435c1d` | phase-15.1: second-revision code - larger benchmark + unique pools, revision statistics... |
| `1ae0a8c9a305` | `ccb916cd97c5` | `725ecf56fa1e` | phase-15: second-revision results - run 20261208T061358Z-a9fef9cf (larger benchmark, co... |
| `c0db5def23b4` | `3898d587cb5f` | `ee48ed4d77c8` | release: public repository URL in CITATION.cff, README (clone line, CI badge) and paper... |

The commit that adds this file and the later ones are not in the table (they were made after the rewrite).

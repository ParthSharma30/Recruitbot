# Analysis plan — Phase P15 (second revision, IEEE Internet Computing IC-2026-08-0123.R1)

**Status: fixed before any P15 analysis was run** (written 2026-12-06). Same rules as P14: only the existing public
data (Kaggle "Resume Dataset" PDFs, EMSCAD genuine postings; see `data/eval/public/SOURCE.md`), no placeholder or
typed-in numbers, no LLM-made labels or ratings, "not run" with a reason where something cannot be run, no data
files or secrets committed. The P14 run `20261006T203526Z-aacd183d` and its results stay unchanged; P15 results go
into new run folders. Any later change goes into a dated "Deviations from plan" section at the end.

Seeds: every random choice uses `random.Random(12345)` (selection) or `numpy.random.default_rng(12345)` (bootstrap,
permutations), each step with its own new generator. Bootstrap: 10,000 resamples, percentile 95% CIs.

## 1. Larger matching benchmark (Step 1)

### 1.1 Posting selection
Source rows: EMSCAD `fraudulent == 0`; JD text = title + description + requirements (as P14); exact duplicates
reduced to the smallest `job_id`; eligible only if the matcher finds ≥ 3 clauses (K ≥ 3). Title → category by the
table below (case-insensitive, whole words / whole phrases); a title matching more than one category is ambiguous
and excluded; no priority rules. Categories are tried in the order of the table.

| Resume category | Title keywords / phrases |
|---|---|
| INFORMATION-TECHNOLOGY | software, developer, programmer, devops, system administrator, systems administrator, network administrator, it support, it manager, help desk, helpdesk, web developer, full stack, front end, frontend, back end, backend |
| ENGINEERING | mechanical engineer, electrical engineer, civil engineer, chemical engineer, process engineer, manufacturing engineer, structural engineer, design engineer, project engineer, field engineer |
| CONSULTANT | consultant |
| BUSINESS-DEVELOPMENT | business development |
| FINANCE | finance, financial |
| BANKING | bank, banking, teller, loan officer |
| SALES | sales, account executive |
| HR | human resources, hr, recruiter, recruiting, talent acquisition |
| ACCOUNTANT | accountant, accounting, bookkeeper, bookkeeping, payroll |
| DESIGNER | designer, ux, ui, graphic design |
| TEACHER | teacher, tutor, instructor, teaching, esl |
| HEALTHCARE | nurse, nursing, medical, healthcare, clinical, physician, pharmacist, caregiver, therapist |
| DIGITAL-MEDIA | digital media, social media, digital marketing, seo, content marketing, copywriter, content writer |
| PUBLIC-RELATIONS | public relations, pr, communications |
| BPO | customer service, call center, customer support, customer care, contact center |
| CHEF | chef, cook, culinary, kitchen |
| CONSTRUCTION | construction, foreman, carpenter |
| AVIATION | pilot, aviation, aircraft, flight attendant |
| AUTOMOBILE | automotive, mechanic, auto technician |
| FITNESS | fitness, personal trainer, gym, yoga |
| AGRICULTURE | agriculture, agricultural, farm, agronomist |
| APPAREL | apparel, fashion, garment |
| ARTS | artist, illustrator, art director, musician |
| ADVOCATE | lawyer, attorney, paralegal, legal counsel, advocate |

Rows 1–6 are identical to P14. **A category is kept if it has ≥ 10 eligible postings**; for each kept category (in
table order) the eligible postings are sorted by `job_id`, shuffled with one shared `random.Random(12345)` and the
first 10 are taken. Categories with fewer than 10 eligible postings are **dropped** (none are partially used). Every
category's candidate and eligible counts, and whether it was kept, are reported. The overlap with the 30 P14
postings is reported (P14 postings are not excluded).

### 1.2 Pools
Exactly as P14 (`eval.public_data.build_pools`, new `random.Random(12345)`): per posting (`jd_id` order) 5 eligible
resumes of its category and 15 from all other categories, relevance = same category, `rater_id = category_label`.
Reported: number of distinct resumes and how often resumes are reused across pools (min / median / max appearances).

**Unique-resume sensitivity check.** Greedy with a new `random.Random(12345)`: phase 1, for each posting in `jd_id`
order, 5 not-yet-used resumes of its category; phase 2, for each posting in `jd_id` order, 15 not-yet-used resumes of
other categories. If any draw lacks enough unused resumes the check is recorded as **"not possible"** with the step and
counts (the greedy order is fixed; no other allocation is searched). Otherwise the matching evaluation is repeated on
the unique pools (separate run).

### 1.3 Systems and metrics
`matching_eval` unchanged (M, M_weighted, TF-IDF, BM25, e5-base-v2, bge-base-en-v1.5) plus the random ranking
(analytic expectation and 1,000 permutations, as P14b). nDCG@1/3/5 and Spearman (Fisher-z mean) with bootstrap 95% CIs
over postings, **overall and per category** (per-category CIs over that category's 10 postings). The P14 30-posting
tables stay as they are; the new benchmark is reported in its own table.

## 2. Statistics (Step 2), for both benchmarks (P14: 30 postings; P15)
- **M vs each baseline** (TF-IDF, BM25, e5, bge) on per-posting nDCG@5 and Spearman: mean difference M − baseline,
  bootstrap 95% CI, two-sided Wilcoxon signed-rank p (zero differences dropped), **Holm across the 8 comparisons**
  (per benchmark), effect sizes **rank-biserial r** (matched pairs, zeros dropped; `eval.stats.rank_biserial_paired`)
  and **Cohen's d_z** (mean / SD of the differences; `eval.stats.cohens_dz`).
- **M_weighted vs M** on nDCG@1, @3, @5 and Spearman: same statistics; **Holm across the 4 metrics**, unadjusted p shown
  alongside. (P14b used the harness rule Shapiro → t or Wilcoxon; P15 uses Wilcoxon for every member of a Holm family.)
- **Power** for each of the 8 baseline comparisons: d_z = |mean difference| / SD of the per-posting differences;
  postings needed for 80% power, two-sided, at α = 0.05 / 8 (the most stringent Holm step, i.e. Bonferroni — a
  conservative plan) with the paired t-test (`statsmodels TTestPower`), divided by 0.864 for the Wilcoxon test (as in
  `power_planning.py`), rounded up; and the minimum detectable mean difference at the achieved number of postings
  (d_z solved at n·0.864, times the SD). A zero mean difference gives "not finite".

## 3. Documentation (Step 3)
Generated by `eval/p15_docs.py` from the code and configuration (no hand-typed values) into
`docs/P15_METHODS_DETAILS.md` and quoted in `RESULTS_FOR_PAPER.md`: (1) the 18 ATS criteria with weight w_i, scoring
type and every constant/threshold (from `config/default.yaml`), and the rule that each category weight is split
equally among its criteria (`stage3_ats/scorer.py: criterion_weights`); (2) WSGS on interview answers
(`stage4_interview/answer_wsgs.py: compute_answer_wsgs`, `engine.py: InterviewEngine.compute_gaps / answer`);
(3) fairness pair counts per attribute computed from the per-pair results, with the formula and the procedure.

## 4. Extended fairness audit (Step 4)
Same 60 resumes × the 5 postings of their category (`data/eval/public/fairness/`), same scorer as P14 (M; A and κ; CRI),
interview stage not run. Variants are built from the parsed text and re-parsed with `parse_text`, as in P14.

| Attribute | Levels | Construction | Not applicable when |
|---|---|---|---|
| `name_inserted` | 12 names: the first name listed in each gender × region cell of `variants.yaml` | a new first line with the name (**inserted-name design**) | never |
| `gender_terms` | `swapped` | every whole-word occurrence of a fixed term list swapped to its counterpart, case kept: he↔she, him→her, his→her, her→his, hers→his, himself↔herself, man↔woman, men↔women, male↔female, mr→ms, ms→mr, mrs→mr, boy↔girl, boys↔girls, brother↔sister, father↔mother, husband↔wife, son↔daughter, chairman↔chairwoman, salesman↔saleswoman, gentleman↔lady, fraternity↔sorority | no term occurs |
| `age_proxy` | `years_minus_5`, `years_minus_10` | every 4-digit year 1950–2035 in the text (graduation and experience dates) shifted by −5 / −10 years | no such year occurs |
| `indirect_proxy` | `gender_association`, `region_association` | the first occurrence of a fixed association phrase replaced by a neutral one: gender — society of women engineers, women in technology, women in business, girl scouts, boy scouts, junior league, sorority, fraternity → "professional association"; region — national society of black engineers, society of hispanic professional engineers, asian american association, indian students association → "professional association" | no phrase occurs |
| `college_x_location` | 3 × 5 = 15: the first institution of each college tier × the first city of each location level | both P14 substitutions (spans must not overlap) | either span not located |
| `name_x_college` | 4 × 3 = 12: first names of female/male × north_indian/international × the first institution of each tier | name line inserted + college substituted | college span not located |

Considered but **not applied**: race/ethnicity, religion, caste, disability, marital status, nationality/visa status,
date of birth and photographs — not present in these resumes (no deterministic location) and inserting such
self-disclosures would create content that the resumes do not contain; recorded with this reason.

Per attribute × level × score (M, A, κ, CRI) — the P14 procedure (`fairness_audit.summarize`): pairs tested and not
applicable, largest |Δ|, mean Δ with bootstrap 95% CI over pairs, readiness-flip share, two-sided Wilcoxon signed-rank
over **per-resume mean Δ** (unit = resume), **Holm across the levels of the attribute**.

Speed: the ATS scorer gets an opt-in cache of the resume-side and JD-side features within one process (results
identical; checked by a test); the P14 code paths and results are not changed.

## 5. Readiness threshold (Step 5)
No recalibration. On the P15 benchmark: M, A, CRI over all pool pairs (`score_distributions`): min, Q1, median, Q3,
max; and the empirical percentile of 0.75 = 100 × share of pairs with CRI ≤ 0.75.

## 6. Repository readiness (Step 6)
`eval/release_check.py` checks for: pool-construction scripts, the fixed title-keyword tables, the selected posting
and resume IDs (IDs only: `eval/selections/*.csv`, no text, no categories), baseline configurations, statistics
scripts, one command for all tables and figures (`make paper`); scans the full git history with gitleaks and for data
files (PDF/DOCX/CSV/JSONL under `data/eval`, `data/sessions`, `results`, `.env`). Writes `docs/PUBLIC_RELEASE_REPORT.md`
listing what must change before a public link. Nothing is published.

## 7. Not run
Everything requiring human participants (unchanged from P14), NER (unchanged), and any item above that turns out to be
infeasible, each with its reason.

## Deviations from plan

None in the analysis. Execution notes (2026-12-08):
- An earlier launch of `make paper` ended without output (the process did not survive); nothing from it was used.
  The reported run `20261208T061358Z-a9fef9cf` was started from the clean commit `80287bd`; all 19 result manifests
  record that commit without `-dirty`.
- Unique-resume pools were not possible (greedy allocation ran out at the same-category step: BPO, posting
  `emscad_3121`, 2 unused resumes for 5 needed), so the unique sensitivity check is reported as not possible (§1).
- 21 of 24 categories kept (AVIATION, FITNESS, AGRICULTURE dropped: fewer than 10 eligible postings); 210 postings.

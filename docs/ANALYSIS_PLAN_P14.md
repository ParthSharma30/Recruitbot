# Analysis plan — Phase P14: automated evaluation on public data

**Status: fixed before any data was selected or evaluated.** Written and committed on 2026-10-06, before the
datasets were downloaded. Nothing below may be changed after results are seen; any later change goes into the dated
section "Deviations from plan" at the end, with the reason.

## 0. Ground rules

- **No gold label is created or edited** by the authors, by this code or by any LLM. Relevance comes only from the
  resume category assigned by the dataset (objective metadata); nothing else is used as ground truth.
- Only datasets whose source page states a licence permitting research use. Each is recorded in
  `data/eval/public/SOURCE.md` (name, URL, licence as stated, version, download date, SHA-256 of every file).
- The data are never committed or redistributed (`data/eval/` is git-ignored).
- Seeds: sampling `random.Random(12345)` (the project's `reproducibility.global_seed`); bootstrap 10,000 resamples,
  seed 12345 (unchanged harness defaults).
- Everything runs through `make reproduce` with the data folder `data/eval/public/` (§9).

## 1. Datasets

| Role | Dataset | Source | Licence as stated on the source page |
|---|---|---|---|
| Resumes (real PDFs, job category) | "Resume Dataset" by Snehaan Bhawal | https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset | CC0: Public Domain |
| Job postings | "Real / Fake Job Posting Prediction" (EMSCAD, University of the Aegean), mirror by Shivam Bansal | https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction | CC0: Public Domain |

**Caveats recorded with the results:** the resume page states that the resumes were scraped from example resumes on
www.livecareer.com; the CC0 licence is the uploader's declaration and the upstream rights were not verifiable. The job
postings are the EMSCAD research dataset (real postings, 2012–2014); its original site
(emscad.samos.aegean.gr) could not be reached on 2026-10-06, so the licence used is the one stated on the Kaggle mirror.

**Not used: resume NER.** The DataTurks "Entity Recognition in Resumes" dataset states its licence as "Unknown";
the other public resume NER datasets found (Hugging Face `Mehyaar/Annotated_NER_PDF_Resumes`,
`yashpwr/resume-ner-training-data`, MIT) do not document human annotation or the origin of the resumes. Under the
ground rules no dataset qualifies, so the NER evaluation is **not run** (§7).

## 2. Resumes: parsing and eligibility

- Every PDF in the dataset's `data/<CATEGORY>/<ID>.pdf` is parsed with the normal PDF path
  (`ResumeParser.parse(bytes, "<ID>.pdf")`). The category is the folder name (e.g. `INFORMATION-TECHNOLOGY`).
- A resume is **eligible** if parsing succeeds, `file_format_valid` is true and it yields at least one resume unit
  for matching (experience bullet or skills line, spec 7.1). Ineligible resumes are counted per category and reason;
  they are never repaired or replaced by the CSV text.
- The CSV's `Resume_str`/`Resume_html` columns are not used (the PDF path is evaluated).

## 3. Job postings: selection

- Source rows: EMSCAD with `fraudulent == 0` only.
- JD text = `title` + newline + `description` + newline + `requirements` (empty fields skipped). `company_profile`
  and `benefits` are not included (company boilerplate and benefits; the matcher removes such clauses anyway).
- Exact duplicates (same title, description and requirements) are reduced to the one with the smallest `job_id`.
- **Title → category table** (case-insensitive, whole-word match on the posting `title`; written before selection):

| Resume category | Title keywords / phrases |
|---|---|
| INFORMATION-TECHNOLOGY | software, developer, programmer, devops, "system administrator", "systems administrator", "network administrator", "it support", "it manager", "help desk", helpdesk, "web developer", "full stack", "front end", frontend, "back end", backend |
| ENGINEERING | "mechanical engineer", "electrical engineer", "civil engineer", "chemical engineer", "process engineer", "manufacturing engineer", "structural engineer", "design engineer", "project engineer", "field engineer" |
| CONSULTANT | consultant |
| BUSINESS-DEVELOPMENT | "business development" |
| FINANCE | finance, financial |
| BANKING | bank, banking, teller, "loan officer" |

  A posting whose title matches keywords of **more than one** category is ambiguous and excluded (no priority
  rules). A posting matching none is not eligible.
- A JD is eligible only if the matcher finds at least 3 JD clauses (K ≥ 3) after boilerplate removal.
- **Sampling:** for each of the six categories in the order above, the eligible postings are sorted by `job_id`,
  shuffled with one `random.Random(12345)` instance (`rng.shuffle`; shared across the six categories, used in that
  order), and the first 5 are taken → 30 JDs. If a category has fewer than 5 eligible postings, all are taken and the shortfall is reported;
  no posting is moved from another category.

## 4. Matching evaluation (spec 15.2)

- **Pools:** for each JD (in `jd_id` order), 20 resumes drawn with a new `random.Random(12345)` instance (separate
  from the JD sampling) via `rng.sample`: **5 resumes of the JD's category** and **15 resumes from all other 23 categories** (uniform over the
  eligible resumes of those categories, listed sorted by category then ID; same-category resumes sorted by ID), without replacement within a pool; a resume may appear in several pools.
- **Relevance:** grade 1 if the resume's category equals the JD's category, else 0; `rater_id = "category_label"`
  (one objective label source). Inter-rater agreement (Krippendorff's α) is **not computed**: there is a single
  label source and no raters. The harness warnings about < 3 raters and < 15 JDs are expected and reported.
- **Systems and metrics** (unchanged `matching_eval.py`): NDCG@1, @3, @5 and Spearman ρ with bootstrap 95% CIs over
  JDs for RecruitBot M, M_weighted, TF-IDF, BM25, e5-base-v2 and bge-base-en-v1.5.
- **Interpretation limit:** category membership is a proxy for relevance, not a judgment of fit by a person.

## 5. Other analyses on the sampled data

- **Matching ablation (spec 15.5, part 1):** M vs M_weighted on the same pools (`ablations.py`); its interview parts
  are not run (§7).
- **Sensitivity (spec 15.7):** `sensitivity.py` on the matching data (α, λ, β, τ, γ as in the protocol); δ and φ need
  interview answers and human ratings and are reported as not run.
- **Fairness audit (addendum 12.1):** 60 resumes = 10 per target category (categories in the §3 order), sampled with
  a new `random.Random(12345)` instance via `rng.sample` from the eligible resumes (sorted by ID), independently of the
  pools. `fairness/consent.csv` marks them
  `source=public` (public dataset whose licence permits research use; no personal consent exists or is needed for
  CC0 example resumes). Each resume is scored against the 5 JDs of its own category. All variants of
  `data/eval/fairness/variants.yaml` (draft) are applied; where a span cannot be located (e.g. no PERSON name in the
  contact section, which is expected for these example resumes) the variant is `not_applicable` — **names are never
  invented or inserted**. The interview-stage check is **not run** (its follow-up decisions need logged answers from
  participants).
- **Latency (per stage, with the hardware from the run manifest):** `latency_eval.py` (new) times, for every resume
  in the 30 pools (each parsed once) and every pool pair: Stage 1 parse, Stage 2 match, Stage 3 ATS rules. For one
  pair per JD (the first same-category resume of the pool): Stage 3 LLM advice and Stage 4 question-pool building
  with the local model (latency only — no question quality is assessed). Reported: n, median, IQR, p95 per stage.
  Stage 5 (answer feedback) needs typed answers and is not run.

## 6. Power planning

`power_planning.py` runs unchanged (no data needed).

## 7. Not run, with reasons (listed in `data/eval/public/NOT_RUN.yaml`)

| Analysis | Reason |
|---|---|
| `ner_eval` | no public resume NER dataset with both a clear research licence and documented human annotation (§1) |
| `ats_eval` (resume study) | requires human participants and recruiter ratings |
| `interview_eval` | requires human participants |
| `llm_reliability` | requires logged answers from interview participants |
| `sus` | requires human participants |
| `participant_flow` | requires human participants |
| `stats` (pre-declared hypotheses H1–H4, S1–S3) | all require study data; S4 (NDCG@5 M vs TF-IDF) is reported descriptively from `matching_eval` only |

`ablations.py` and `sensitivity.py` run their public-data parts and report the interview parts as not run.
No interview effectiveness, user improvement, recruiter rating or external-ATS number is produced.

## 8. What the paper may and may not claim

Only numbers from the results of this plan, each with its file path and run ID, are listed in `RESULTS_FOR_PAPER.md`.
It must not claim interview effectiveness, user improvement, agreement with recruiters, performance of any external
ATS, NER accuracy, or generalization beyond these two datasets.

## 9. Execution

1. `python -m eval.public_data download` — Kaggle API (token supplied by the author); SHA-256 of every file into
   `SOURCE.md`.
2. `python -m eval.public_data prepare` — eligibility (§2), JD selection (§3), pools (§4), fairness sample (§5);
   writes the harness layout under `data/eval/public/` (`matching/`, `fairness/`, `latency/`, `NOT_RUN.yaml`) and a
   selection log.
3. `make reproduce DATA=data/eval/public` — the normal pipeline; analyses listed in `NOT_RUN.yaml` are recorded as
   "not run: <reason>", every other missing input still fails loudly.

## Deviations from plan

**None.** The plan was executed as written (checked 2026-10-07). Execution notes, which are not changes to the plan:

- The first full run was **aborted** (results folder renamed `..._ABORTED_dirty_tree`, not used): a console-print change to `eval/reproduce.py` was made while it ran, so its manifests recorded a `-dirty` commit. The run was restarted on a clean tree; the reported run is **`20261006T203526Z-aacd183d`** (commit `8c40c11`, every manifest clean). Its matching scores, summary and ablation are byte-identical to the aborted run's (determinism check).
- Some postings mapped by the fixed title table are only loosely related to the category (e.g. 'Cleaning Consultant', 'Senior Recruitment Consultant' under CONSULTANT; a banking-recruiter posting under BANKING). The table was not changed after seeing them; this is reported as a limitation.
- No resume in the fairness sample has a PERSON name in its contact section (the LiveCareer examples are anonymous), so all 72 name variants are `not_applicable` for every resume; no name was inserted.

**Clarification before any data was downloaded (2026-10-06):** the random-number use in §3–§5 was made exact
(separate generators seeded 12345 for the JD sampling, the pools and the fairness sample; `rng.shuffle` / `rng.sample`;
list orders). The rest of the plan is unchanged; at this point no dataset had been downloaded.

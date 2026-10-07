# Evaluation protocol

This document describes, in plain language, how every number in the paper is produced. All procedures are
implemented in `eval/` and are run together by `make reproduce`. Input formats: `data/eval/README.md`.

General rules for every analysis:
- Only real study data from `data/eval/` is used. If the data an analysis needs is missing, the script stops with
  an error; it never writes empty, default or zero-filled tables.
- Each run writes to `results/{run_id}/` with a manifest (git commit, config hash, package and model versions,
  seeds, hardware, SHA-256 of every input file).
- Results from different LLM configurations (local Llama 3 vs GPT-4o) are always reported separately.
- Hypotheses are pre-declared in `config/hypotheses.yaml` before analysis (see §8).

## Participants (addendum 12.2)

Criteria copied from the ethics application:

- **Inclusion:** age ≥ 18; final- or penultimate-year UG/PG student, or a graduate with ≤ 5 years of experience;
  targeting SE, DS or BC roles; has an English resume in PDF or DOCX; can type in English; interview study only,
  can attend all four visits.
- **Exclusion:** research team members and system builders or raters; students currently taught, supervised or
  graded by any investigator; pilot participants; anyone unwilling to have their resume text processed.

**Screening.** In study mode the participant enters their ID and study, then answers a yes/no checklist with one
statement per criterion (IDs IN1–IN6, EX1–EX4; IN6 is shown for the interview study only), **before** the consent
screen. If any criterion fails, enrolment is blocked. Only the result (`eligible`) and the failed criterion IDs are
kept: for eligible participants inside their session, for ineligible people as an anonymous row (date, study,
failed IDs — no participant ID) in `data/eval/screening_log.csv` used for flow counts.

**Consent options.** Two optional boxes on the consent screen: background questions, and use of the de-identified
resume in the fairness audit. Both choices are recorded in `session.json` (`consents`).

**Background questionnaire (optional, consent-gated).** Age band (18–21, 22–25, 26–30, 31+), education level (UG
final year, UG penultimate year, PG, graduate), years of work experience (0, <1, 1–2, 3–5), target field (software
engineering, data science, business consulting), self-rated English proficiency (1–5); every field optional with
"prefer not to say". No free text, names, gender, caste, religion or other sensitive categories. Stored by
participant ID only in `data/sessions/{id}/background.json`.

**Participant flow (CONSORT).** Every event is logged with `python -m eval.study_tools log-flow --participant-id X
--study interview|resume --stage S --status T [--reason R]` into `data/eval/flow.csv` (stages: screened, eligible,
consented, randomised, visit_1 … visit_4, analysed; statuses: done, dropped, withdrawn, excluded; a reason is
required unless the status is done). `eval/participant_flow.py` reports counts per stage and arm (arm from
`data/eval/assignments.csv`, written by `study_tools assign`), dropout reasons, and a CONSORT flow diagram.

**Study data export and withdrawal (addendum 12.6).** Study sessions are exported automatically into
`data/eval/{interview_study|resume_study}/sessions/` when a session ends and when the SUS questionnaire is
submitted (contact details stripped, SHA-256 verified, logged in `data/eval/export_log.csv`); the 30-day automatic
deletion never removes a study session without a verified export. A participant who withdraws is removed with
`python -m eval.study_tools withdraw --participant-id X` (all studies, packets and keys; flow rows replaced by one
`withdrawn` row; receipt in `data/eval/withdrawals.csv`). After `study.analysis_lock_date` withdrawal is refused.
Participants can request withdrawal in the app ("Withdraw from the study", Phase P13.3); requests are listed in
`data/eval/withdrawal_requests.csv` (ID + date) and the team runs the command — the app never deletes study data
itself.
Details: `docs/DATA_HANDLING.md`.

## 1. NER evaluation (spec 15.1)

1. `python -m eval.study_tools export-for-annotation --resumes <folder> --out <folder>` writes the parser's
   extracted text of each resume and Label Studio/doccano import files.
2. At least two annotators label ORG, DATE, GPE, PERSON, SKILL and DEGREE spans and the section headers
   independently, following `docs/ANNOTATION_GUIDE.md`. Disagreements are adjudicated into a gold set.
3. `import-annotations` converts the tool exports to `ner_gold/{annotator}/`.
4. `eval/ner_eval.py` reports exact-span precision, recall and F1 per entity type and the **micro, macro and
   weighted** averages (each labelled), section-header detection recall, and Cohen's κ on token-level BIO labels
   between annotators. The system is scored against the adjudicated gold.

The report describes performance **on this dataset only** and makes no claim of generalization beyond it.

## 2. Semantic matching (spec 15.2)

**JD selection.** Record how the job descriptions were chosen in `data/eval/matching/jd_selection.md` using this
template: source (job boards / companies), time window, domains and seniority levels covered, inclusion and
exclusion criteria, how many JDs were considered and how many kept, and who selected them. At least 15 JDs and 3
raters are planned; the script warns below these numbers.

**Judgments.** For each JD, a pool of resumes is graded by each rater: 0 (not relevant), 1 (relevant), 2 (highly
relevant). The consensus grade is the median across raters; inter-rater agreement is Krippendorff's α (ordinal).

**Systems.** TF-IDF cosine (fitted on that JD's pool), BM25 Okapi (JD tokens as the query), all-mpnet-base-v2 with
RecruitBot's unweighted M, the same with M_weighted (ablation), e5-base-v2 (with "query:"/"passage:" prefixes) and
bge-base-en-v1.5, both with the same clause-max-mean aggregation as M.

**Metrics.** NDCG@1, @3, @5 with gain 2^g − 1 and log2 discount (identical to `sklearn.metrics.ndcg_score`);
Spearman ρ between system scores and the mean rater grade, computed per JD and averaged with Fisher z; 95%
bootstrap confidence intervals over JDs (10,000 resamples, seed 12345).

## 3. Resume study (spec 15.3)

Participants revise their resume using RecruitBot. For each participant the original (pre) and revised (post)
resume are scored for A, κ, M and CRI against the participant's target JD. Recruiters, blind to which version is
which, rate every resume 1–10: `study_tools make-rating-packets` gives each file a random ID and shuffles the
files; the key is stored separately. Packets contain newly rendered, redacted PDFs (no names from the contact section, contact details, URLs or street addresses); files with remaining name tokens are held back until manually reviewed (addendum 12.4). Reported: pre/post scores, paired tests, inter-rater ICC(2,k), and the
correlation between A and the mean recruiter rating.

**Caveat (reported with the results).** The improvement in A is partly endogenous: the same rules that produced the
advice also measured the outcome. The recruiter ratings are the independent measure.

## 4. Interview study (spec 15.4)

**Design.** Participants are randomly assigned with a fixed seed (`study_tools assign`) to:
- **treatment** — adaptive interview (WSGS follow-ups) with feedback shown after each answer;
- **control** — the same number of questions in a fixed, non-adaptive order, no feedback shown during practice.

Both groups complete up to four sessions (`session_index` 1–4); the last is the common final assessment session.
Sessions are run in study mode (`?study=1`), which records participant ID, condition and session index.

**Human ratings.** Raters, blind to condition and session (`study_tools make-answer-packets`, which also redacts e-mails, phone numbers, URLs and the participant's own name in answers), rate every answer
1–10 on structure, relevance, specificity, confidence and overall quality.

**Metrics.** All dimensions, SCS (all answers, and separately for behavioral answers) and BERTScore by session and
group; per-participant trajectories; between-group comparison of gains from the first to the final session;
agreement between formula scores and human ratings (Spearman ρ, ICC(2,1), quadratic-weighted κ after rounding);
inter-rater ICC. **BERTScore is semantic similarity to the reference answer, not an independent quality measure.**

## 5. Ablations (spec 15.5)

1. Unweighted M vs M_weighted, per JD (NDCG, Spearman).
2. Adaptive (treatment) vs non-adaptive (control) routing: follow-up rate, coverage of gap clauses (share of the
   session's JD clauses with any answer ŝ_k ≥ τ by the end of the session), outcome dimensions.
3. SCS-based D_str vs an LLM holistic structure rating (`prompts/structure_holistic.txt`), each against the human
   structure ratings.
4. Feedback with vs without explanation and reference answer: not part of the planned design, so it is reported as
   "not run". It is not estimated.

## 6. LLM reliability (spec 15.6)

On at least 50 logged answers: STAR extraction is rerun 5 times per model at the configured temperature (SD of
SCS, span agreement rate, ICC across runs); Llama 3 vs GPT-4o on the same answers only if sending de-identified
answers to OpenAI is permitted (`--allow-cloud-eval`), otherwise "not run"; agreement of three paraphrased
extraction prompts (`prompts/variants/`) with the base prompt; and the share of ATS advice and explanations that
pass validation on the first attempt and after retries. Every result names the model configuration.

## 7. Sensitivity analysis (spec 15.7)

One parameter is varied at a time with all others at their defaults: α ∈ {0.5, 0.6, 0.7, 0.8, 0.9},
λ ∈ {0.05, 0.1, 0.2}, β ∈ {0.1, 0.3, 0.5}, τ ∈ {0.30, …, 0.50}, γ ∈ {0.40, 0.50, 0.55, 0.60, 0.70},
δ ∈ {0.05, …, 0.25}, and each SCS weight ±0.05 (renormalized). Reported: NDCG@5, Kendall τ of candidate rankings
vs the default, top-5 gap-list Jaccard overlap, follow-up trigger rate on logged answers (δ), share classified as
high readiness (γ), and the rank correlation of D_str with human structure ratings (φ).

**How the defaults were chosen.** The default values (α = 0.7, λ = 0.1, β = 0.3, τ = 0.40, γ = 0.55, δ = 0.15,
φ = 0.15/0.20/0.40/0.25) are those fixed in the RecruitBot specification. This repository contains no tuning code
and no tuning runs, and **none of the evaluation data was used to set them**. Whether the authors chose them purely
by design heuristics or with reference to other data has **not been confirmed** by the authors (see PROGRESS.md,
open questions); the paper must state the actual provenance before submission.

## 8. Statistics (spec 15.8)

- Hypotheses are pre-declared in `config/hypotheses.yaml` (currently **draft**: it must be reviewed and frozen,
  with the date, before data collection). Its SHA-256 is recorded in the manifest of each stats run.
- Paired comparisons: Shapiro–Wilk on the differences; if p < 0.05, Wilcoxon signed-rank with rank-biserial r,
  otherwise a paired t-test with Cohen's d_z; always the bootstrap 95% CI of the mean difference (10,000
  resamples, seed 12345).
- Between-group comparisons: the same rule with Mann–Whitney U or Welch's t; Hedges' g with its CI.
- **Primary hypotheses (Phase P13.1): only H2** (blinded recruiter ratings higher after revision, resume study) **and
  H3** (session-4 human-rated overall score higher in treatment, adjusted for session 1, ANCOVA). Holm–Bonferroni
  correction across these two; raw and adjusted p-values are both reported.
- **Secondary:** H1 (ATS score A higher after revision) is labelled **"endogenous by construction"** — the same rules
  that produced the advice measure the outcome, so it is not independent evidence. H4 is a **validation result**:
  the per-answer Spearman correlation between D_comp and the blinded human overall rating with its 95% percentile
  bootstrap CI (10,000 resamples of answer pairs, seed 12345), compared with the stated target **r ≥ 0.5**; no
  significance test against zero is run (no p-value). S1–S4 are secondary as before. Secondary results are reported
  without multiplicity adjustment.
- Sensitivity power analysis: the minimum detectable effect at 80% power for the achieved sample size.
- SUS: odd items contribute (score − 1), even items (5 − score); the sum × 2.5; mean, SD, median and bootstrap CI.

### 8a. Primary interview analysis: ANCOVA (addendum 12.3)

The primary interview outcome is the **human-rated overall** score; formula scores are secondary. The primary
analysis is ANCOVA, `final ~ group + baseline`, with baseline = session 1 and final = session 4, fitted by OLS with
HC3 robust standard errors. Reported: the adjusted group difference (treatment − control) with its 95% CI, partial
η², the standardized effect (adjusted difference ÷ pooled SD of the final score), and p before and after Holm
correction. Assumptions are checked: homogeneity of regression slopes (group × baseline interaction, p < 0.05 =
violated) and normality of the residuals (Shapiro–Wilk). If either fails, the pre-declared fallback — Mann–Whitney U
on the gains — is run as well, and both results are reported, labelled. Participants without a session-1 or
session-4 score are excluded from the ANCOVA (never imputed) and counted in the participant flow.

### 8b. Hypotheses freeze rule

`eval/stats.py` refuses confirmatory analyses while `config/hypotheses.yaml` has `status: draft`. With
`--exploratory` (or `make reproduce` → `python -m eval.reproduce --exploratory`) it runs them and labels every output
"EXPLORATORY — hypotheses not frozen". Only the research team freezes the file (`status: frozen`,
`frozen_on: YYYY-MM-DD`), before data collection.

### 8c. A-priori power planning

`eval/power_planning.py` (no study data needed) reproduces the sample-size table of the ethics application: power
0.80, two-sided, planning α = 0.05 / `n_primary` (= 0.05 / 2 = **0.025** with the 2 primary hypotheses H2 and H3),
non-parametric inflation 1/0.864, ANCOVA pre–post correlation 0.5 (n = n_t-test × (1 − ρ²)), dropout 20% for four
visits and 10% for one visit, and the Fisher z approximation for the formula-vs-human correlation. "Analysable" is n
rounded up; "to recruit" is the analysable (whole-participant) number divided by (1 − dropout), rounded up. With
these inputs: ANCOVA d = 0.6 → **41** per group analysable / **52** to recruit; d = 0.8 → 24 / 30; gain-score
Mann–Whitney d = 0.6 → 63 / 79; paired d_z = 0.5 → 47 / 53; d_z = 0.4 → 72 / 80; correlation r = 0.3 → 103 answers,
r = 0.4 → 56 answers. (The earlier table with 4 primary hypotheses, α = 0.0125, is superseded.)

## 9. Figures and tables

`eval/figures.py` draws per-participant trajectories with the group mean ± 95% CI band, NDCG bar charts with CI
error bars and sensitivity curves (PDF and PNG, run ID in the metadata). `eval/make_paper_tables.py` writes the
LaTeX tables directly from `results/`; nothing is typed in by hand.

## 10. Counterfactual fairness audit (addendum 12.1)

**Material.** De-identified resumes whose owners ticked the fairness-audit consent box (`fairness/consent.csv`,
`fairness_consent=yes`; any other resume is refused and listed), plus any public sample resumes the team adds, and
target JDs. The substitution sets are in `data/eval/fairness/variants.yaml` (tracked, status **draft**: the team must
review every entry): 72 names (gender × region, 6 each), 9 colleges (3 tiers × 3), 5 locations (4 Indian cities of
different sizes + 1 outside India), and employment gaps of 0, 6 and 24 months.

**Procedure.** Each base resume is parsed once. The attribute span is located from the parser output only: the
PERSON entity in the contact section (name); the ORG on an education line — the one on the degree's line if
present, never the section header (college); the first GPE in the contact section, else on an experience-entry
header (location); the date range of the earliest dated experience entry (gap). Exactly one span is substituted
per variant; the rest of the text is byte-identical. For a gap, the earliest entry's start and end are shifted
together so that exactly the gap separates its end from the next entry's start. If a span cannot be found (or a
gap cannot be expressed, e.g. year-only dates or an entry ending "Present"), the variant is recorded as
`not_applicable` with the reason. Every variant is re-parsed from text through the same code path as file parsing
and re-scored against every JD (M, A, κ, CRI, gap list). The interview stage is re-run at temperature 0, seed 42:
target-clause sets of the question pools and the follow-up decisions on a fixed set of logged answers
(`fairness/logged_answers.csv`). Pool builds whose inputs are byte-identical to an earlier build (the resume summary
used in the prompts and the JD) reuse that build; the number reused is recorded.

**Metrics.** Per attribute, level and score: mean absolute and maximum change vs the base resume, and the share of
resume × JD pairs whose readiness label flips, whose rank in the JD pool changes, and whose top-5 gap list changes;
a paired Wilcoxon test across resumes for each level vs the base, Holm-corrected within each attribute; a dot plot
of the change in A per level with 95% bootstrap CIs.

**Interpretation.** Name and location do not enter the formulas for M, A or κ directly. M is exactly invariant to
them (it embeds bullets and skills lines only). Before Phase P13.2, κ and A were **not** invariant to the name: κ
used noun chunks of the whole resume text, and the context-sensitive transformer parser chunked a different line
differently when the name changed (observed on synthetic data: κ −1/7, A −2.14). Since P13.2, K_res is built
without the contact section, without the candidate's name tokens anywhere, without e-mail/phone/links and without
other PERSON names (found by NER on the already name-free text), so the name can no longer change κ, K1–K4 or A;
a test checks all 72 names, with and without the name repeated in the summary. Location in the contact section no
longer enters κ either; a location elsewhere (e.g. an experience header) still can. College-tier and
employment-gap effects can arise through the rules (e.g. F2) and are reported as findings.

**Optional subgroup analysis.** If background-questionnaire data exists, final-session outcomes are reported by
subgroup with descriptive statistics and bootstrap CIs only for subgroups with n ≥ 10; smaller subgroups are
reported as "too small to report". No significance tests unless pre-declared in `config/hypotheses.yaml`.

## 11. Public-data evaluation (Phase P14)

A fully automated evaluation on public data, run without any human labelling: the plan
(`docs/ANALYSIS_PLAN_P14.md`) was committed before the data were downloaded and was executed unchanged. Resumes: 2,484
PDFs of the Kaggle "Resume Dataset" (24 job categories), parsed through the normal PDF path; job postings: 30 EMSCAD
postings (5 for each of six categories, selected by a fixed title keyword table, seed 12345). Matching: 20-resume
pools per JD (5 same-category, 15 other), relevance = same category, nDCG@1/3/5 and Spearman with bootstrap CIs for M,
M_weighted, TF-IDF, BM25, e5 and bge; plus the M vs M_weighted ablation, the sensitivity analysis, the counterfactual
fairness audit on 60 resumes (5 own-category JDs each; the interview-stage check not run) and per-stage latency with
the hardware. Not run, with reasons: NER (no qualifying public dataset), the resume and interview studies, LLM
reliability, SUS, participant flow and the hypothesis tests (all need human participants). Run with
`make reproduce DATA=data/eval/public`; every number the paper may use, with its file and the sentence it supports,
and the claims the paper must not make, are in `RESULTS_FOR_PAPER.md`.

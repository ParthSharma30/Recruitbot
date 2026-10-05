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
files; the key is stored separately. Reported: pre/post scores, paired tests, inter-rater ICC(2,k), and the
correlation between A and the mean recruiter rating.

**Caveat (reported with the results).** The improvement in A is partly endogenous: the same rules that produced the
advice also measured the outcome. The recruiter ratings are the independent measure.

## 4. Interview study (spec 15.4)

**Design.** Participants are randomly assigned with a fixed seed (`study_tools assign`) to:
- **treatment** — adaptive interview (WSGS follow-ups) with feedback shown after each answer;
- **control** — the same number of questions in a fixed, non-adaptive order, no feedback shown during practice.

Both groups complete up to four sessions (`session_index` 1–4); the last is the common final assessment session.
Sessions are run in study mode (`?study=1`), which records participant ID, condition and session index.

**Human ratings.** Raters, blind to condition and session (`study_tools make-answer-packets`), rate every answer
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
- Holm–Bonferroni correction across the primary hypotheses; raw and adjusted p-values are both reported.
- Sensitivity power analysis: the minimum detectable effect at 80% power for the achieved sample size.
- SUS: odd items contribute (score − 1), even items (5 − score); the sum × 2.5; mean, SD, median and bootstrap CI.

## 9. Figures and tables

`eval/figures.py` draws per-participant trajectories with the group mean ± 95% CI band, NDCG bar charts with CI
error bars and sensitivity curves (PDF and PNG, run ID in the metadata). `eval/make_paper_tables.py` writes the
LaTeX tables directly from `results/`; nothing is typed in by hand.

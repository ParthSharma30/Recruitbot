# data/eval — REAL evaluation data only

Everything in this folder except this README is git-ignored. Only **real** study data belongs here. Synthetic
fixtures live in `backend/tests/`; the harness refuses to run if a file named `synthetic_*` appears here, and it
only writes to `results/` when it reads from this folder. Every script fails with exit code 2 and a clear message
if the data it needs is missing — it never writes empty or zero-filled tables.

All CSV files are UTF-8 with a header row. IDs are free text without commas.

## 15.1 NER — `ner_gold/`
```
ner_gold/texts/{doc_id}.txt                  # parser-extracted text (written by `study_tools.py export-for-annotation`)
ner_gold/{annotator}/{doc_id}.jsonl          # one {"start": int, "end": int, "label": "ORG|DATE|GPE|PERSON|SKILL|DEGREE"} per line
ner_gold/adjudicated/{doc_id}.jsonl          # adjudicated gold used for the system scores
ner_gold/sections/{doc_id}.json              # gold section headers: [{"line": int, "canonical": "experience"}, ...]
```
Character offsets refer to `texts/{doc_id}.txt`; line numbers are 0-based lines of that file. At least two
annotator folders (besides `adjudicated`) are needed for Cohen's κ. `study_tools.py import-annotations` converts
Label Studio or doccano exports into this format.

## 15.2 Semantic matching — `matching/`
```
matching/jds/{jd_id}.txt
matching/resumes/{res_id}.pdf | .docx
matching/judgments.csv        # rater_id, jd_id, res_id, grade   (grade: 0 not relevant, 1 relevant, 2 highly relevant)
matching/jd_selection.md      # how the JDs were selected (required by docs/EVALUATION_PROTOCOL.md)
```
A JD's candidate pool is the set of resumes judged for it. Warnings are issued below 15 JDs or 3 raters.

## 15.3 ATS / resume study — `resume_study/`
```
resume_study/participants.csv      # participant_id, condition, domain, pre_file, post_file, jd_file
resume_study/files/{pre_file|post_file}     # the resumes (PDF/DOCX)
resume_study/jds/{jd_file}                  # the job description each participant targeted
resume_study/rating_key.csv        # file_id, participant_id, phase (pre|post)   (from make-rating-packets; never shown to raters)
resume_study/recruiter_ratings.csv # rater_id, file_id, rating_1_10            (file_id = blinded packet id)
resume_study/sessions/{session_id}/ # resume-study sessions exported by the app (addendum 12.6)
```
`jd_file` is an addition to the spec's column list: A, κ, M and CRI cannot be computed without the target JD.

## 15.4 Interview study — `interview_study/`
```
interview_study/sessions/{session_id}/session.json      # exported by the app (addendum 12.6); contact details stripped
interview_study/sessions/{session_id}/llm_calls.jsonl   # (+ timings.json, background.json if given)
interview_study/human_ratings.csv   # rater_id, answer_id, structure, relevance, specificity, confidence, overall   (1–10)
```
Each `session.json` must carry `participant_id`, `condition` (treatment|control) and `session_index` (1–4).
`answer_id` in the ratings is `{session_id}:{answer_id}` (e.g. `9a60…:a3`). Raters must be blind to condition and
session (`study_tools.py make-answer-packets` produces blinded packets).

## 15.6 LLM reliability
Uses the interview sessions above (N ≥ 50 logged answers). Cloud (GPT-4o) runs happen only with
`--allow-cloud-eval` **and** `OPENAI_API_KEY`, and only if de-identified data may leave the machine.

## SUS — `sus/responses.csv`
```
participant_id, condition, item_1, ..., item_10     (1–5)
```

## Fairness audit (addendum 12.1) — `fairness/`
```
fairness/resumes/{res_id}.pdf|.docx        # de-identified resumes
fairness/consent.csv                       # res_id, fairness_consent[, participant_id]   (only "yes" is used;
                                           #   participant_id, if given, lets `withdraw` find the resume)
fairness/jds/{jd_id}.txt
fairness/variants.yaml                     # tracked in git (reviewed substitution sets)
fairness/logged_answers.csv                # answer_id, answer   (fixed answers for the follow-up check)
```

## Participant flow (addendum 12.2)
```
flow.csv            # participant_id, study, stage, status, date, reason   (written by study_tools log-flow)
assignments.csv     # participant_id, condition   (copy of study_tools assign output; gives the arm)
screening_log.csv   # date, study, eligible, failed_criteria   (written by the app for ineligible screenings; anonymous)
```

## Export log and withdrawals (addendum 12.6)
```
export_log.csv      # exported_at, session_id, participant_id, study, trigger (session_end|sus|manual), n_files,
                    #   sha256, source_sha256, verified, path        (written by the app / study_tools export-session)
withdrawals.csv     # participant_id, date                            (receipts written by study_tools withdraw)
withdrawal_requests.csv  # participant_id, date                       (requests from the app, Phase P13.3; to process)
```
Keep rating- and answer-packet output folders (`--out`) inside `data/eval/` so that `withdraw` finds them.

## Public-data evaluation (Phase P14) — `public/`
Prepared entirely by code from public datasets (plan: `docs/ANALYSIS_PLAN_P14.md`); nothing in it is labelled by hand.
```
public/raw/{resumes,postings}/      # Kaggle downloads (python -m eval.public_data download); never committed
public/SOURCE.md                    # name, URL, licence, version, download date, SHA-256 of every file
public/selection/                   # eligibility of every resume, posting log, selected JDs, pools, summary.json
public/matching/                    # same layout as matching/ above; rater_id = category_label, grade 1 = same category
public/fairness/                    # 60 resumes (source=public), pairs.csv (own-category JDs), settings.yaml
public/latency/pairs.csv            # jd_id, res_id, llm_stages
public/NOT_RUN.yaml                 # analyses not run on public data, each with its reason
```
Run with `make reproduce DATA=data/eval/public`.

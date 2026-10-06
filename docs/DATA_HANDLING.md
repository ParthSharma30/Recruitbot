# Data handling

RecruitBot is **local/offline by default**. It offers **no formal privacy guarantee**: it is research software,
and this document describes exactly what it does so that users and ethics reviewers can judge it.

## What is stored, where, and for how long

All runtime data lives in `data/sessions/{session_id}/` (git-ignored), one folder per session:

| File | Contents |
|---|---|
| `session.json` | Session metadata (creation time, optional participant ID, study condition and session index, whether the cloud model was allowed, provider name); the **text extracted** from the resume and its parse (sections, entities, bullets, contact details found in the text); the job description and job title; match and ATS results; interview pools, questions, **typed answers**, per-answer gap scores; feedback results (scores, STAR spans, reference answers, explanations); SUS responses if given |
| `llm_calls.jsonl` | Every LLM call: prompt ID and SHA-256, the **rendered prompt** (which contains resume/JD/answer text), the raw response, the parsed output, model, parameters, latency, validation status |
| `timings.json` | Stage names and wall-clock latencies |
| `background.json` | Only if the participant ticked the background-questions box: `{participant_id, answers}` with the allowed values of the optional questionnaire (no free text) |
| `original_upload.pdf/.docx` | **Not stored** by default. Only if `privacy.store_original_uploads: true` |

- The uploaded file name is not stored (only its extension), because file names often contain a person's name.
- **Retention:** sessions older than `privacy.session_retention_days` (default **30 days**) are deleted when the
  server starts and every 24 hours after that.
- **Deletion:** "Delete my data" in the Report page (`DELETE /api/sessions/{id}`) removes the whole session
  folder immediately. In-memory embedding caches for the session are dropped at the same time.
- Evaluation data (`data/eval/`) and harness outputs (`results/`) are git-ignored; they are kept until the research
  team deletes them, under the study's own data-management plan.

## What is transmitted

| Provider | When | What leaves the machine |
|---|---|---|
| **Ollama (default)** | Always, unless the session opted into the cloud | Nothing. Prompts go to the Ollama server at `127.0.0.1:11434` on the same computer. |
| **OpenAI (`gpt-4o-2024-08-06`)** | Only if `OPENAI_API_KEY` is set on the server **and** the user selected "Allow cloud model" for that session (the UI shows a warning) | For that session, every LLM prompt is sent to OpenAI: resume text (in ATS advice prompts and the interview system prompt), job-description clauses, questions and the user's answers (STAR extraction, explanations), plus the request parameters. Embeddings, parsing, scoring and BERTScore still run locally. |

- Models are loaded from the local cache with `HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1`; Hugging Face
  telemetry is disabled. No third-party analytics or telemetry exist in the backend or the frontend.
- The test `test_full_session_offline_with_ollama_and_no_text_in_logs` runs a complete session with all
  non-localhost network connections and DNS lookups blocked and asserts that none was attempted.
- The frontend and backend bind to `127.0.0.1`; CORS allows only the local frontend origins.

## Logs

Server logs contain only session IDs, stage names, HTTP paths/status codes and timings — never resume, JD or
answer text. Libraries that log document content at debug level (pdfminer, HTTP tracing) are pinned to WARNING
(`backend/recruitbot/logging_policy.py`). A test enables DEBUG logging for a full session and asserts that no
resume, JD or answer fragment appears in logs, stdout or stderr. (The LLM call log `llm_calls.jsonl` in the
session folder *does* contain the prompts; it is part of the session data and is deleted with it.)

## Study data

- Participants are identified by study IDs only; study mode asks for no names.
- **Rating packets are de-identified (addendum 12.4).** Each resume is parsed and redacted: the PERSON entities of
  the contact section and every exact (case-insensitive) re-occurrence of those names, e-mail addresses, phone
  numbers, URLs (LinkedIn, GitHub, portfolio) and contact-section street-address lines become `[REDACTED]`. The
  redacted text is rendered to a **new** plain PDF (sections and bullets kept; photos and the original text layer
  never distributed; title, author, producer and other metadata empty, fixed dates). Remaining occurrences of the
  participant's individual name tokens (e.g. a first name in a project title) are listed in
  `KEY_do_not_share/redaction_report.csv`, and that file is held back in `held_back_pending_review/` until a person
  checks it and runs `study_tools mark-reviewed --out <folder> --file-id <id> --reviewer <name>` (logged in
  `reviews.csv`). Blinded file IDs; the key, full key and report stay in `KEY_do_not_share/`.
- Interview-answer packets redact e-mails, phone numbers, URLs and the participant's own name; company and college
  names stay because they are content.
- The consent text (`docs/consent_text.md`) is a placeholder that must be approved by the ethics committee; the
  UI shows a "NOT APPROVED" banner until `study.consent_approved: true`.
- Cloud evaluation of study answers (reliability study) runs only with an explicit `--allow-cloud-eval` flag and
  should be used only if the study's approval permits sending de-identified answers to OpenAI.

## Screening and participant flow (addendum 12.2)

The eligibility checklist keeps only its result and the failed criterion IDs. For eligible participants these are
stored in their session (`screening`); for ineligible people only an anonymous row (date, study, failed IDs) is
appended to `data/eval/screening_log.csv` — no ID, name or answers. Consent choices (`consents.background`,
`consents.fairness_audit`) are stored in `session.json`. `data/eval/flow.csv` holds participant ID, study, stage,
status, date and reason per flow event.

## Fairness audit data (addendum 12.1)

The counterfactual fairness audit uses only de-identified resumes whose owners ticked the fairness-audit consent
box (`data/eval/fairness/consent.csv`), plus public sample resumes added by the team. Resumes without
`fairness_consent=yes` are refused and listed in `refused_no_consent.csv` (IDs only). The substitution lists
(`variants.yaml`) contain synthetic attribute values, not participant data.

## Wording

Describe the system as "local/offline by default". Do not describe it as privacy-preserving or as providing any
privacy guarantee.

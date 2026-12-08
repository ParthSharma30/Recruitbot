# Paper vs. implementation deviations

Every difference between the research paper and this implementation. Each entry gives the requirement, what
was done instead, why, and the impact on the paper's claims. Part A lists the deviations already known in spec
Section 19. Part B lists deviations and interpretation decisions introduced during the build (including the addendum, Phase P12).

## Index

- A1. NER label set
- A2. NER equation
- A3. TSR
- A4. ConversationChain
- A5. Underspecified ATS criteria
- A6. Lexicons
- A7. Follow-up cap and session length
- A8. Role of FAISS
- A9. M clipping
- A10. Hardware claims
- A11. Chain-of-thought
- B-Config-1. Configuration additions
- B-Schema-1. Schema additions
- B-LLM-1. Lenient JSON extraction
- B-LLM-2. Retry prompt
- B-Text-1. What "tokens" means for plain counts
- B-Parser-1. Wrapped-line merge exclusions
- B-Parser-2. Numbered bullet markers
- B-Parser-3. Experience entries: company and title
- B-Parser-4. Unmapped PDF glyphs
- B-Parser-5. DOCX list paragraphs
- B-Parser-6. Extracted character count
- B-Parser-7. Entity spans
- B-Lexicon-1. Skills lexicon curation
- B-Lexicon-2. Undotted two-letter degrees
- B-Matcher-1. JD paragraphs
- B-Matcher-2. Boilerplate patterns
- B-Matcher-3. Floating-point tolerance for CRI and ŝ
- B-Matcher-4. No resume units
- B-ATS-1. Keyword sets (κ)
- B-ATS-2. Metric regexes are case-insensitive
- B-ATS-3. Synonym application (K2)
- B-ATS-4. Criterion details the table leaves open
- B-ATS-5. Advice when nothing failed
- B-Interview-1. ConversationChain wiring
- B-Interview-2. Pointer semantics in Algorithm 1
- B-Interview-3. Behavioral question assembly
- B-Interview-4. Behavioral pool details
- B-Interview-5. Regeneration of near-duplicates
- B-Interview-6. Follow-up generation failure
- B-Interview-7. Study control condition
- B-Interview-8. Integration test size
- B-Feedback-1. STAR extraction failure
- B-Feedback-2. Empty answers
- B-Feedback-3. Reference answer validation
- B-Feedback-4. BERTScore implementation
- B-Feedback-5. Explanation number check
- B-Feedback-6. Lexicon tokenization
- B-API-1. Endpoint and body additions
- B-Privacy-1. Offline defaults and log hygiene
- B-Frontend-1. Number display
- B-Frontend-2. Study-mode inputs
- B-LLM-3. JSON strings with raw line breaks
- B-Interview-9. Repeated situational dilemmas
- B-Feedback-7. Hedge words named in the retry message
- B-Eval-1. Data-format details the spec leaves open
- B-Eval-2. Matching-evaluation details
- B-Eval-3. Statistics details
- B-Eval-4. Sensitivity and ablation details
- B-Fairness-1. Fairness-audit implementation decisions (addendum 12.1)
- B-Study-1. Screening, consent options and flow (addendum 12.2)
- B-Stats-1. Power planning and ANCOVA details (addendum 12.3)
- B-Redaction-1. De-identification details (addendum 12.4)
- B-Release-1. Release files (addendum 12.5)
- B-Export-1. Study-data export, retention and withdrawal details (addendum 12.6)
- B-Stats-2. Two primary hypotheses and recruitment rounding (Phase P13.1)
- B-ATS-6. K_res without the contact section and without names (Phase P13.2)
- B-Study-2. Delete vs withdraw in study mode (Phase P13.3)
- B-Stats-3. GPL-free reliability statistics (Phase P13.4)
- B-LLM-4. One retry after an Ollama server error (Phase P13 acceptance)
- B-Public-1. Public-data evaluation choices (Phase P14)
- B-Public-2. Phase P14b additions

---

## Part A — Known deviations (spec Section 19)

### A1. NER label set
- **Requirement (paper):** the NER model emits ORG, DATE, GPE, PERSON, SKILL and DEGREE.
- **Implemented:** `en_core_web_trf` (OntoNotes labels) supplies ORG, DATE, GPE, PERSON; `LOC` is mapped to `GPE`; all other OntoNotes labels are discarded. SKILL and DEGREE come from a spaCy `entity_ruler` placed before `ner` (`overwrite_ents=false`), built from `data/lexicons/skills.txt` and `data/lexicons/degree_patterns.jsonl`. Companies found as GPE inside experience sections are relabelled ORG when listed in `data/lexicons/company_gazetteer.txt` (`source=gazetteer_promotion`).
- **Why:** the pretrained model has no SKILL or DEGREE labels.
- **Impact:** the paper must say SKILL/DEGREE are lexicon (rule) matches, not learned NER. SKILL/DEGREE recall is bounded by lexicon coverage.

### A2. NER equation
- **Requirement (paper):** span-level softmax `softmax(W·h_ij + b)`.
- **Implemented:** spaCy's transition-based NER over RoBERTa-base features (as shipped in `en_core_web_trf` 3.7.3).
- **Why:** that is how the model works; no span classifier exists in the pipeline.
- **Impact:** the equation must be corrected or labelled a simplification.

### A3. TSR
- **Requirement (paper):** `TSR(a,b) = 2·|T_a ∩ T_b| / (|T_a| + |T_b|) × 100`.
- **Implemented:** exactly that — a Dice coefficient on lower-cased token multisets (`[a-z0-9&+#]+`), `collections.Counter` intersection; `TSR=0` when both are empty. `rapidfuzz.token_set_ratio` is not used.
- **Impact:** the paper should not imply that this is the fuzzy-matching libraries' "token set ratio".

### A4. ConversationChain
- **Requirement:** LangChain `ConversationChain` + `ConversationBufferWindowMemory(k=8)`.
- **Implemented:** `ConversationChain` + `ConversationBufferWindowMemory(k=8)` work with the pinned langchain 0.2.17 / langchain-core 0.2.43, so they are used as specified (no `RunnableWithMessageHistory` fallback was needed). See B-Interview-1 for how the chain's LLM is wired.

### A5. Underspecified ATS criteria
- **Requirement (paper):** 18 criteria (5+4+5+4) with category weights; several criteria are not defined.
- **Implemented:** the binding definitions of spec Section 8.2 (F1–F5, K1–K4, P1–P5, L1–L4). These are design decisions, notably K4 (evidence placement), P4 (quantified achievement count, μ_v=8) and P5 (scope indicators).
- **Impact:** must be disclosed in the paper as design decisions.

### A6. Lexicons
- **Requirement:** the paper mentions a 47-entry hedge lexicon and a 112-entry header dictionary without listing them.
- **Implemented:** contents defined in `data/lexicons/` (headers_112.yaml, skills.txt, synonyms.yaml, action_verbs.txt, impact_verbs.txt, hedges_47.txt, fillers.txt, scale_nouns.txt, jd_boilerplate_patterns.txt, degree_patterns.jsonl, company_gazetteer.txt, generic_terms.txt, behavioral_bank.yaml). These were written for this implementation.
- **Impact:** must be released with the paper or described.

### A7. Follow-up cap and session length
- **Requirement (paper):** Algorithm 1 has no follow-up cap or termination condition.
- **Implemented:** the [GUARD] lines: at most `max_followups_per_question` (1) follow-up per main question; the session ends after `main_questions_per_session` (8) main questions or when all pools are exhausted; users may end at any time.
- **Impact:** additions to the published algorithm; must be stated.

### A8. Role of FAISS
- **Requirement (paper):** lists FAISS 1.7 without describing its role.
- **Implemented:** per-session `faiss.IndexFlatIP` over L2-normalized resume-bullet embeddings; top-3 bullets for the target gap clause are passed into the follow-up prompt.
- **Impact:** the paper should describe this role.

### A9. M clipping
- **Requirement (paper):** M ∈ [0,1].
- **Implemented:** negative cosine similarities are clipped at 0 (`clip_negative_similarity: true`), so ŝ_k ≥ 0 and M ∈ [0,1].
- **Impact:** state the clipping.

### A10. Hardware claims
- **Implemented:** latency is measured per stage (`timing.py`) on the hardware recorded in each run manifest; nothing is assumed.
- **Impact:** report latency only with the recorded hardware.

### A11. Chain-of-thought
- **Implemented:** the ATS-advice prompt asks for reasoning inside `<scratchpad>…</scratchpad>`, which is stripped before parsing and kept in the call log. No claim is made, in UI or docs, that this reduces hallucination; Section 15.6 measures advice validity rates instead.
- **Impact:** the paper must not claim a hallucination reduction without that evidence.

---

## Part B — Deviations and interpretation decisions introduced during the build

### B-Config-1. Configuration additions
- **Requirement:** every tunable value lives in `config/default.yaml` (Section 4 lists the keys).
- **Implemented:** all Section 4 keys verbatim, plus keys marked `# --- additions ---` for values the spec states elsewhere (PDF tolerances 1.5/3, 6-token header limit, 5-token bullet rule, 500 words/page, 12/6 skills-line split, 5 MB upload limit, F4/F5 thresholds, μ_v, top-3 FAISS, lexicon paths, Ollama URL, CORS origins, consent flag) and two two-column-detection thresholds the spec does not quantify (`column_gap_min_pts`, `column_min_share`, `column_min_vertical_overlap`).
- **Why:** "No magic numbers in code."
- **Impact:** none on formulas.

### B-Schema-1. Schema additions
- **Implemented:** fields marked "addition" in `backend/recruitbot/schemas.py` (e.g. `ParsedResume.lines/text/word_count/page_count_estimated/file_format_valid`, `MatchResult.resume_units`, `ATSResult.keywords/llm_advice_status`, `Turn.answer_id/answer_empty`, `FeedbackResult.question_id/pool/unclipped/reference_status/explanation_source/star_extraction_valid`, `RunManifest.script/config_path/extra`).
- **Why:** needed for traceability, for showing the best-matching resume line, and for the analyses in Section 15.
- **Impact:** none on formulas. `M_weighted` is deliberately **not** part of `MatchResult` (it is not shown to users); it is returned only to the ablation code.

### B-LLM-1. Lenient JSON extraction
- **Requirement:** strip code fences, parse, validate.
- **Implemented:** after removing the scratchpad and code fences, if the text is not JSON by itself, the substring from the first `{` to the last `}` is parsed. Schema validation is unchanged.
- **Why:** local models often add a sentence around the JSON object.
- **Impact:** none on validity: the parsed object must still pass the same schema and validators.

### B-LLM-2. Retry prompt
- **Implemented:** the retry text appended after a validation failure is itself a versioned prompt file (`prompts/_retry_invalid_output.txt`) whose hash is logged.
- **Why:** "no inline prompt strings in code".

### B-Text-1. What "tokens" means for plain counts
- **Requirement:** several rules count "tokens" without naming a tokenizer (bullet ≥ 5 tokens, JD clause ≥ 4 tokens, L3 8–30 tokens, word counts for F4/DOCX pages).
- **Implemented:** the spec 10.2 word tokenizer `[A-Za-z0-9']+` everywhere a plain count is needed (`text_utils.word_tokens`). Header eligibility (≤ 6 tokens) uses the TSR tokenizer `[a-z0-9&+#]+`, since it is part of the TSR pass.
- **Why:** one deterministic, model-independent definition.
- **Impact:** none on the formulas; counts may differ by a few tokens from a spaCy tokenization.

### B-Parser-1. Wrapped-line merge exclusions
- **Requirement (6.1):** merge a continuation line into the previous bullet when three conditions hold.
- **Implemented:** the three conditions, plus: never merge a line that is a section header (σ ≥ 85) or contains a date.
- **Why:** otherwise a header such as "EDUCATION" or an entry line "Engineer | Acme | Jan 2020" following an unpunctuated bullet would be swallowed by that bullet, which deletes a section.
- **Impact:** none on formulas; prevents section loss.

### B-Parser-2. Numbered bullet markers
- **Requirement (6.4):** `\d+[.)]` starts a bullet.
- **Implemented:** `\d+[.)]` not followed by another digit, so "3.5 GPA" or "8.4/10" are not bullets.

### B-Parser-3. Experience entries: company and title
- **Requirement (6.3):** company = first ORG in the header line "or the line next to it"; title = remaining non-date text.
- **Implemented:** the header line is searched first, then the next line, then the previous line (only short, non-bullet, non-header lines in the same section). The title is the header line with date mentions, DATE/GPE entities and the company removed (locations are removed as well as dates, otherwise "Bengaluru" would become a title). If nothing remains, the same residual of the adjacent line is used.
- **Known limitation:** if the NER does not label the company ORG (e.g. it labels "Swiggy" PERSON in a fixture), the company is left `null`; the gazetteer promotion applies only to GPE as specified.

### B-Parser-4. Unmapped PDF glyphs
- **Implemented:** pdfminer reports glyphs without a Unicode mapping as `(cid:N)`. A leading `(cid:N)` on a line is read as the bullet glyph `•`; other occurrences are removed; the count is added to `warnings`.
- **Why:** bullet glyphs in real PDFs are frequently unmapped; without this, bullet detection would depend on the PDF producer.

### B-Parser-5. DOCX list paragraphs
- **Implemented:** Word stores list markers in numbering properties, not in the paragraph text. Paragraphs with `w:numPr` or a "List…" style get a `•` prefix so they are detected as bullets, exactly as the rendered document shows them. DOCX fonts fall back through the paragraph style's base-style chain.

### B-Parser-6. Extracted character count
- **Implemented:** `extracted_char_count` counts non-whitespace characters of the normalized text (used for the < 200 scanned-PDF rule and F3).

### B-Parser-7. Entity spans
- **Implemented:** leading/trailing whitespace tokens that the NER occasionally includes in a span are trimmed (offsets adjusted). Entity text always equals `text[start_char:end_char]`.

### B-Lexicon-1. Skills lexicon curation
- **Implemented:** 2,104 skills. Single-letter "c" is excluded (it matches "C-suite", "Grade C"); "r" is kept. Skills that are also common English words were removed (e.g. "make", "rest", "shell", "safe", "slack", "notion", "helm", "puppet", "epic", "planning", "organization", "initiative"); their unambiguous forms remain (e.g. "rest apis", "shell scripting", "chef infra", "microsoft outlook").
- **Impact:** SKILL recall for those bare words is reduced; precision is higher.

### B-Lexicon-2. Undotted two-letter degrees
- **Implemented:** undotted forms that are also English words or units (BE, BS, BA, MA, MS, ME) are matched only in upper case; their dotted forms (B.E., M.S.) match case-insensitively. Other undotted forms (BTech, MBA, PhD, BSc…) match case-insensitively. "Associate" alone is not a degree (it is a job title); "Associate degree" / "Associate of …" are. Patterns are generated by `scripts/build_degree_patterns.py`.

### B-Matcher-1. JD paragraphs
- **Requirement (7.1):** bullet lines are clauses; non-bullet paragraphs are split into sentences with spaCy.
- **Implemented:** a paragraph is a run of consecutive non-blank, non-bullet lines. A short line (≤ `heading_max_tokens` = 6 word tokens) that does not end in `. , ; ? !` is treated as a heading and kept as its own segment rather than glued onto the next sentence. Every segment then goes through the same ≥ 4-token and boilerplate filters.
- **Why:** pasted JDs contain headings ("Requirements", "About us") without punctuation; gluing them onto the next sentence would change that sentence's embedding and weight.
- **Impact:** none on the formulas; only affects how text is cut into clauses.

### B-Matcher-2. Boilerplate patterns
- **Implemented:** `data/lexicons/jd_boilerplate_patterns.txt` (equal opportunity, benefits, salary, about us, how to apply), applied with `re.search`, case-insensitive. The list is a design decision and must be released with the paper.

### B-Matcher-3. Floating-point tolerance for CRI and ŝ
- **Implemented:** `readiness_label` returns "high" only when `CRI − 0.75 > 1e-12`, so mathematically equal values (e.g. 0.55·0.75 + 0.45·0.75, which is 0.7500000000000001 in floating point) are "not_high" as the strict inequality requires. ŝ_k is also capped at 1.0 (a cosine of unit vectors cannot exceed 1; anything above is float error).

### B-Matcher-4. No resume units
- **Implemented:** if a resume has no experience bullets and no skills lines, M is undefined; the matcher raises a validation error (HTTP 422) instead of reporting a number.

### B-ATS-1. Keyword sets (κ)
- **Implemented as written in 8.1:** SKILL matches are taken from the **whole JD text**; noun chunks only from the **JD clauses** (after boilerplate removal). Consequence: a skill mentioned only in boilerplate (e.g. "insurance" in "We offer health insurance") enters K_JD. SKILL terms are the lower-cased surface text; noun-chunk terms are lemmatized, lower-cased, with stopwords, punctuation, letter-less tokens and `generic_terms.txt` removed, and kept when 1–3 tokens remain.
- **Impact:** κ is computed exactly as specified; the boilerplate effect should be noted when interpreting κ.

### B-ATS-2. Metric regexes are case-insensitive
- **Implemented:** the four metric patterns of 8.2 are applied with `re.IGNORECASE`, so "$5M", "₹2 Cr" and "3X" count. The year exclusion uses bare 4-digit integers in [1950, 2035]; dates are month-year and MM/YYYY mentions; phones are 10–15-digit sequences. A plain quantity needs a `scale_nouns.txt` token among the next 3 word/number tokens. Tenure words ("years", "months") are not scale nouns.

### B-ATS-3. Synonym application (K2)
- **Implemented:** a keyword term is replaced by its canonical form if the whole term is a key in `synonyms.yaml`; otherwise each token is mapped individually.

### B-ATS-4. Criterion details the table leaves open
- F1(d) is applicable only when a summary/objective section exists; it passes if that section starts before every experience/education section that exists.
- F2: "May YYYY" is both an abbreviation and a full month name; such dates join whichever of `Mon YYYY` / `Month YYYY` is otherwise more frequent (ties → `Mon YYYY`).
- K3: the job title is the UI field, else the first non-empty JD line with ≤ 8 tokens. If no job title or no resume title exists, x = 0 with an explanatory evidence string.
- K4: a matched keyword "appears" in a bullet if it occurs as a whole word in the bullet's lower-cased text, or contiguously in its lemma or surface token sequence.
- Ratio criteria with "÷ bullets" (P1, P2, P3, P5, L2, L3) and L4 give x = 0 when there are no experience/project bullets (the spec states this for P1; applied consistently).
- Action-verb bullet: the first non-punctuation token's lemma is used.
- Impact verb: a bullet contains one if any token's text or lemma is in `impact_verbs.txt` (past and base forms listed).
- L4: each bullet's trailing `. ; :` is removed before joining with ". ", to avoid "..".
- `category_subtotals[cat]` = Σ_cat w·x / Σ_cat w × 100 (a 0–100 category score).

### B-ATS-5. Advice when nothing failed
- **Implemented:** if no criterion has x < 0.5, no LLM call is made, `llm_explanations_valid = true` and `llm_advice_status = "no_failed_criteria"`. If the LLM is unavailable or never validates, `llm_explanations_valid = false` and only the rule evidence is shown.
- **Single sentence rule:** advice is rejected if it contains a line break or a sentence terminator (`.!?`) followed by whitespace and more text. This also rejects abbreviations such as "e.g. x"; the model is then retried with the error.

### B-Interview-1. ConversationChain wiring
- **Implemented:** the chain's LLM is a small LangChain `LLM` adapter (`ProviderLLM`) that sends every call through `LLMClient.complete_rendered`, so the local-by-default provider, seed 42, temperature and the JSONL call log apply to chain calls too. The chain prompt (`prompts/interview_conversation.txt`) contains `{system}` = rendered `interview_system.jinja` (InitPrompt(R, J, "hiring manager")), `{history}` (memory B) and `{input}` (rendered `q_followup.jinja`). Memory is rebuilt from the stored turns on each request (questions as AI messages, answers as Human messages), so the window holds the last 8 (question, answer) pairs. The logged prompt hash for a chain call is SHA-256 over the three prompt-file hashes.

### B-Interview-2. Pointer semantics in Algorithm 1
- **Requirement:** "q ← first question from ptr … q_{t+1} ← next unused question from ptr; rotate ptr Q_T → Q_B → Q_S → Q_T (skip empty pools)", with the acceptance test "pool rotation order is T, B, S".
- **Implemented:** taking a question from the pool at ptr advances ptr to the next pool, so main questions come T, B, S, T, B, S, T, B. Empty or exhausted pools are skipped.

### B-Interview-3. Behavioral question assembly
- **Implemented:** the LLM fills only the ACTION slot of the STAR template (`prompts/star_question_template.txt`) from the entry's bullets; the question is that template rendered with the validated action. This guarantees the exact template wording.

### B-Interview-4. Behavioral pool details
- Experience entries without bullets are skipped (there is nothing to draw an action from). The bank (`behavioral_bank.yaml`, 32 prompts) fills the pool, in file order, until it holds `behavioral_min` questions; this also covers questions dropped because the LLM output never validated.

### B-Interview-5. Regeneration of near-duplicates
- **Implemented:** every generation prompt lists the questions accepted so far ("do not repeat"). A regeneration after a near-duplicate (cosine > 0.90) adds the duplicate to that list. With a fixed seed, re-sending the identical prompt would return the identical text, so the list is what makes the single regeneration meaningful.

### B-Interview-6. Follow-up generation failure
- **Implemented:** if WSGS calls for a follow-up but the LLM output never validates (one line, one question mark, ≤ 80 words) or the provider is unavailable, no follow-up is invented: `Turn.followup_error` records why and the algorithm continues with the else branch (next main question).

### B-Interview-7. Study control condition
- **Implemented:** sessions with `condition="control"` run the same pools in the same fixed rotation with follow-ups disabled (non-adaptive), per spec 15.4.

### B-Interview-8. Integration test size
- **Implemented:** the real-Ollama integration test uses reduced pool sizes (1/1/1) and 3 main questions so it finishes in about a minute on the test machine. The unit tests drive the full-size configuration (8 main questions).

### B-Feedback-1. STAR extraction failure
- **Implemented:** if the STAR-extraction output never validates (JSON/schema) after the retries, `star_extraction_valid = false`, all flags are `extraction_failed`, and `SCS`, `D_str` and `D_comp` are `null` (not 0): a structure score is never guessed. The other dimensions are still computed. Analyses must filter on `star_extraction_valid`.
- **Flags:** each component is flagged `verbatim`, `empty`, `non_verbatim_rejected` (spec), or `extraction_failed`.

### B-Feedback-2. Empty answers
- **Implemented:** when `n_tokens == 0`: `D_con = 1` and the answer is flagged empty (spec); STAR extraction is skipped (all spans empty, SCS = 0); the raw `D_rel` is set to 0 because an empty string has no meaning to compare (it is then clipped to 1).

### B-Feedback-3. Reference answer validation
- **Implemented:** the reference must contain ≥ 3 quantified details (the system's own metric regex) and no hedges (the 47-entry lexicon); for behavioral questions the model returns the four STAR parts as separate JSON fields, which must all be non-empty and are joined in S-T-A-R order. Otherwise it is retried; after the retries `reference_answer = null` and no BERTScore is computed. The prompt states that the reference's numbers are illustrative (it is a model answer, not the candidate's history).

### B-Feedback-4. BERTScore implementation
- **Implemented:** a cached `bert_score.BERTScorer(model_type="roberta-large", lang="en", rescale_with_baseline=False, idf=False)`, whose F1 equals `bert_score.score(...)[2]` for the same pair (tested to 1e-6), so the 1.4 GB model is not reloaded per answer. BERTScore is reported as "semantic similarity to the reference answer".

### B-Feedback-5. Explanation number check
- **Implemented:** scores are passed to the explanation prompt rounded to one decimal. Every number in the explanation (regex `\d+(\.\d+)?`) must equal, numerically, a number that appears in the rendered prompt (scores, counts, the 1–10 scale, the answer's own numbers). The explanation must also have 2–4 sentences. After the retries the deterministic template `prompts/feedback_explain_fallback.jinja` is used (`explanation_source = "template"`).

### B-Feedback-6. Lexicon tokenization
- **Implemented:** hedges/fillers are matched on lower-cased `[a-z0-9']+` tokens (curly apostrophes normalized) using a global longest-first, non-overlapping pass over both lexicons together.

### B-API-1. Endpoint and body additions
- **Implemented:** in addition to the Section 12 table: `GET /api/sessions/{sid}/timings` (spec 12), `GET /api/study/consent` (consent text + approval flag for study mode), `POST /api/sessions/{sid}/sus` (10 SUS item scores; score computed with the spec 15.8 formula). `POST /api/sessions` also accepts `session_index` (1–4), needed by the interview study (15.4).
- **Control condition:** `/interview/answer` returns `feedback: null` and `feedback_hidden: true` for `condition="control"` (no feedback during practice); the feedback is still computed and stored for analysis.
- **Uploads:** only the file extension is stored, never the uploaded file name (it often contains the candidate's name).

### B-Privacy-1. Offline defaults and log hygiene
- **Implemented:** importing `recruitbot` sets `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` unless the environment already sets them, so cached models are used and nothing is fetched at runtime (`make models` downloads beforehand). Loggers of libraries that log document content (pdfminer logs every PDF string at DEBUG; HTTP tracing libraries) are pinned to WARNING (`logging_policy.py`). The log-leak test found the pdfminer leak before this policy was added.

### B-Frontend-1. Number display
- **Implemented:** every number from the API is rendered with `String(value)` — full precision, no rounding, no substitution; `null` is shown as "unavailable". Component tests assert exact rendering. (The LLM coaching text may quote one-decimal values, which are the values it was given; see B-Feedback-5.)

### B-Frontend-2. Study-mode inputs
- **Implemented:** study mode (`?study=1`) asks for the participant ID, the condition and the session index (1–4) from the assignment sheet produced by `study_tools.py assign`, then shows the consent text with a "NOT APPROVED" banner until `study.consent_approved` is true. The SUS form appears on the Report page.

### B-LLM-3. JSON strings with raw line breaks
- **Found in the P8 end-to-end run:** Llama 3 put literal line breaks inside JSON string values; Python's strict parser rejected every attempt, so no reference answer was produced. `parse_json_object` now uses `json.loads(..., strict=False)`, which accepts control characters inside strings without changing content. Schema validation is unchanged.

### B-Interview-9. Repeated situational dilemmas
- **Found in the P8 end-to-end run:** with a fixed seed, the situational prompt for questions 2 and 3 was identical to that of question 1 except for the accepted list, so the model proposed the same dilemma again and both were dropped as near-duplicates (pool of 1 instead of 3). Two prompt-design changes: every rejected near-duplicate is added to the "do not repeat" list of all later generations, and each situational question is centred on a different JD clause (round-robin over clauses: "Centre the dilemma on this requirement: …"). After the change the same JD produced 3 distinct situational questions with no drops.

### B-Feedback-7. Hedge words named in the retry message
- **Found in the P8 end-to-end run:** the reference answer kept containing one hedge word and the retry message did not say which. The validation error now lists the hedge words found (e.g. `"could"`), which the retry prompt passes back to the model. The rule itself (no hedges) is unchanged.

### B-Eval-1. Data-format details the spec leaves open
- **Resume study:** `participants.csv` has an extra `jd_file` column (A, κ, M and CRI need the target JD), and `rating_key.csv` (from `make-rating-packets`) maps blinded `file_id`s back to participant and phase.
- **Interview study:** sessions are the unchanged session folders (`session.json`, `llm_calls.jsonl`); human-rating `answer_id`s are `{session_id}:{answer_id}` so they are unique across sessions.
- **NER:** the gold format uses character offsets into the exported text (`texts/{doc_id}.txt`); section-header gold is a list of `{line, canonical}`.
- All formats are documented in `data/eval/README.md`.

### B-Eval-2. Matching-evaluation details
- e5-base-v2 uses `query: ` for JD clauses and `passage: ` for resume units; bge-base-en-v1.5 is used without an instruction prefix (the spec asks only for the same aggregation). Both use clause-max-mean with negative cosines clipped at 0, like M.
- NDCG uses sklearn's tie-averaging so it equals `sklearn.metrics.ndcg_score` on gains 2^g − 1 (tested to 1e-9 with ties). A JD whose gains are all 0 has undefined NDCG and is excluded (NaN), not scored as 0 or 1.
- Spearman ρ is computed per JD only when both the system scores and the mean grades vary and the pool has ≥ 3 resumes; per-JD ρ values are averaged with equal weights in Fisher z space.
- TF-IDF is fitted on the JD plus that JD's resume pool.

### B-Eval-3. Statistics details
- ICC(2,1)/ICC(2,k) are the Shrout–Fleiss two-way random-effects, absolute-agreement coefficients (`ICC(A,1)`/`ICC(A,k)` in McGraw–Wong notation); since P13.4 computed by `eval/reliability.py` (see B-Stats-3).
- If a test has too few observations (< 3 per sample) it is reported as "not run" with the reason; it is never estimated. Holm–Bonferroni is applied over the primary hypotheses that were actually tested.
- `config/hypotheses.yaml` is marked **draft**: the hypotheses were written from the study design in the spec and must be reviewed and frozen by the research team before data collection. Its SHA-256 is recorded in every stats manifest.

### B-Eval-4. Sensitivity and ablation details
- The sensitivity analysis runs the pipeline once and re-evaluates the formulas analytically per parameter value (identical inputs for every variant). The rankings varied are M_weighted for α, λ, β, τ (M itself does not depend on them) and CRI for γ. δ and φ need interview data; without it they are recorded as "not run".
- Ablation 3 uses a new prompt, `prompts/structure_holistic.txt` (1–10 structure rating, temperature 0). Ablation 4 is recorded as "not run" because the study design has no arm without the explanation and reference answer.
- `llm_reliability` requires N ≥ 50 logged answers (`--min-answers` can only be lowered explicitly, e.g. in tests). Inter-model results require `--allow-cloud-eval` and a key; otherwise "not run".

### B-Fairness-1. Fairness-audit implementation decisions (addendum 12.1)
- **Text entry point:** `ResumeParser.parse_text(text, like=base)` runs the same `_from_extracted` path as file parsing; file-level facts that text cannot carry (file type, page count, DOCX estimate flag, fonts) are copied from the base resume so only the text differs. Tested: re-parsing a resume's own text reproduces its parse exactly.
- **College span:** the NER sometimes labels the header word "EDUCATION" as ORG, so header lines are excluded and the ORG on the same line as a DEGREE entity is preferred.
- **Gap definition:** "shift the dates of the earliest entry only" is implemented as shifting its start and end by the same number of months so that exactly the gap separates its end from the next entry's start (duration and all other dates unchanged); month-year formats and capitalisation are preserved. Year-only dates, a missing end date, or fewer than two dated entries make the gap variant `not_applicable`.
- **Interview stage:** pool builds with byte-identical inputs (the resume summary used in the prompts and the JD) are reused instead of re-generated, because the prompt would be identical; the count is recorded in the manifest. The fixed logged answers come from `fairness/logged_answers.csv` (answer i is checked against question i modulo the pool size). `--skip-interview-stage` records the stage as "not run".
- **Variants file location:** `data/eval/fairness/variants.yaml` is tracked via a `.gitignore` exception; all other fairness data stays untracked.
- **Finding (resolved in P13.2, see B-ATS-6):** κ and A were not invariant to the name (see EVALUATION_PROTOCOL §10), because κ used noun chunks of the full resume text and the parser is context-sensitive.

### B-Study-1. Screening, consent options and flow (addendum 12.2)
- **Ineligible screenings** are recorded anonymously (date, study, failed criterion IDs, no participant ID) in `data/eval/screening_log.csv`, so CONSORT counts include them while storing nothing else about ineligible people; eligible results travel with the created session. The API refuses to create a session whose screening result is ineligible (HTTP 403).
- **Study type:** sessions record `study` ("interview" | "resume"); IN6 (four visits) is asked only for the interview study.
- **Fairness consent:** the consent screen offers a second optional box (de-identified resume may be used in the fairness audit), stored as `consents.fairness_audit`; the audit itself reads `fairness/consent.csv`.
- **Arm** in the flow report comes from `assignments.csv` (the spec's flow.csv has no arm column); without it, arms are "unassigned" with a warning.
- **API additions:** `GET /api/study/screening-criteria`, `POST /api/study/screening`, `POST /api/sessions/{sid}/background` (403 without background consent; 422 for any value outside the allowed set or any extra field).

### B-Stats-1. Power planning and ANCOVA details (addendum 12.3)
- **ANCOVA sample size** uses the design-factor method: n per group = n(two-sample t-test, d) × (1 − ρ²) with ρ = 0.5. This reproduces the ethics-application table exactly (an alternative — inflating d to d/√(1 − ρ²) — gives 49 instead of 48 for d = 0.6). "To recruit" was computed from the unrounded n (changed in P13.1, see B-Stats-2).
- **ANCOVA inference:** OLS with HC3 robust standard errors and the usual large-sample (normal) inference of `statsmodels` `fit(cov_type="HC3")`; partial η² from the type-II ANOVA of the same (non-robust) model.
- **Fourth primary hypothesis (superseded by P13.1, see B-Stats-2):** to match the ethics application's 4 primary hypotheses, the draft `hypotheses.yaml` had H1 (A pre/post), H2 (recruiter ratings pre/post), H3 (ANCOVA on human overall), H4 (formula D_comp vs human overall, Spearman, one-sided).
- **Freeze rule:** a file counts as frozen only with `status: frozen` **and** a `frozen_on` date.

### B-Redaction-1. De-identification details (addendum 12.4)
- **Names:** the participant's names are the PERSON entities in the parsed contact section. Full names are redacted wherever they re-occur (exact, case-insensitive, whitespace-tolerant, whole word). Individual name tokens elsewhere (≥ 2 letters) are not auto-redacted — they are reported for manual review and the packet is held back (`held_back_pending_review/`) until `mark-reviewed`.
- **Addresses:** a contact-section line is treated as a street address if, after removing e-mails/URLs/phones, it contains a street cue (road, street, nagar, sector, flat, block, floor, layout, …) or a 6-digit PIN / 5-digit ZIP; the whole line is replaced.
- **URLs:** `http(s)://`, `www.`, LinkedIn/GitHub/GitLab paths, and bare domains with common TLDs (.com, .in, .io, .dev, .me, .org, .net, .co, .ai, .app, .site, .xyz).
- **Output format:** every packet file is a new PDF rendered with reportlab from the redacted text (also for DOCX inputs); reportlab is therefore a runtime dependency. A limitation: if the NER does not tag the name as PERSON, the name is not known and only the token report (empty in that case) can't catch it — reviewers should still skim packets.
- **Answer packets:** the participant's names come from the PERSON entities of the session's parsed resume contact section.

### B-Release-1. Release files (addendum 12.5)
- `NOTICE` added (Apache-2.0 convention) carrying the Llama attribution; not requested by the addendum but required in spirit by the Apache licence and the Meta licence's notice clause.
- `THIRD_PARTY_NOTICES.md` is generated by `scripts/third_party_notices.py` from local metadata so it can be regenerated at every release; it lists the direct dependencies, not the full transitive tree (the lock file `uv.lock` / `package-lock.json` records those).
- `CITATION.cff` `version` is 1.1.0, the tag created at the end of P12 (v1.0.0 marks the end of P11).

### B-Export-1. Study-data export, retention and withdrawal details (addendum 12.6)
- **In-process call.** The export logic lives in `backend/recruitbot/study_export.py`; the API calls it directly and `study_tools export-session` is a thin wrapper around the same function. The addendum says the API calls `study_tools export-session`; spawning the evaluation CLI from the server would make the application depend on the `eval/` package, so both share one function instead. Behaviour is identical.
- **Session end** includes the interview ending on its own (main-question limit or pools exhausted): `ended_at` is then set and the session exported, as well as on `POST …/interview/end` and `POST …/sus`. A study session needs a study: `POST /api/sessions` with a `participant_id` but no `study` (and no `condition`, which implies the interview study) returns 422.
- **Contact stripping beyond the parse.** The ATS-advice prompt quotes the resume text, so `llm_calls.jsonl` contains the contact line. The export removes every exact occurrence of the participant's e-mail addresses, phone numbers and links (found with the parser's own patterns) from all exported files, not only from `resume.contact`; log lines without such strings stay byte-identical. Names are kept. `resume_study` exports go to `resume_study/sessions/{session_id}/`.
- **Verification** compares the read-back copy with the bytes written (one SHA-256 over sorted per-file hashes) and records the SHA-256 of the live files too; retention additionally requires that the live session has not changed since the export. Sessions with an unreadable `session.json` are kept (they might be study sessions). An export failure is logged and reported (`study_export.verified = false`) but does not fail the participant's request.
- **"Delete my data"** for a study session deletes the working copy only and says so in the confirmation dialog; the exported copy is removed by withdrawal.
- **Withdrawal** follows links by column name: `participant_id`, then `session_id`, `answer_id` and `file_id` anywhere in `data/eval/`, and `res_id`/`doc_id` only inside the folder of the CSV that linked them. The replacement flow row keeps the study and the last stage reached (needed to count the withdrawal in the CONSORT diagram), status `withdrawn`, the withdrawal date and a fixed reason; the arm is lost with the deleted assignment row. "After the lock date" is read literally: withdrawal is still possible on the lock date itself; afterwards it is refused with exit code 3. `--dry-run` was added.

### B-Stats-2. Two primary hypotheses and recruitment rounding (Phase P13.1)
- **Primary set:** only H2 (blinded recruiter ratings) and H3 (ANCOVA on the human-rated overall score) are primary; `n_primary: 2`, so the planning α is 0.05/2 = 0.025 and Holm runs over two hypotheses. H1 (ATS score A) is secondary and labelled "endogenous by construction". H4 is a secondary **validation result**: Spearman ρ between D_comp and the human overall rating with a 95% percentile-bootstrap CI over answer pairs (10,000 resamples, seed 12345) against the stated target r ≥ 0.5, with no p-value (`test: validation_correlation`; output columns `ci95_lo`, `ci95_hi`, `target`, `point_estimate_meets_target`, `ci_lower_bound_meets_target`). The hypotheses file stays `status: draft`. The per-hypothesis label is written to the column `role_label` (the column `label` is reserved for the EXPLORATORY label).
- **Spearman, bootstrap CI:** the correlation stays Spearman (as before), and its CI is a percentile bootstrap because the Fisher-z interval is exact only for Pearson's r; resampling is over answers, not participants, so the CI does not account for answers being nested within participants — state this in the paper or use a participant-level bootstrap if the team prefers.
- **Recruitment rounding changed:** "to recruit" = ceil(ceil(n) / (1 − dropout)), i.e. from the whole number of analysable participants. This is the only rule that reproduces all P13.1 expected values: the old rule (unrounded n / (1 − dropout)) gives **51** instead of the expected **52** for ANCOVA d = 0.6 (40.56/0.8 = 50.70 vs 41/0.8 = 51.25). The two rules give different values for some rows; under the new rule the superseded α = 0.0125 table would have shown 93 instead of 92 for Mann–Whitney d = 0.6, i.e. the two ethics-table versions were computed with different rounding conventions. The ethics application should state which rule it uses.

### B-ATS-6. K_res without the contact section and without names (Phase P13.2)
- **Requirement (spec 8.1):** K_res = SKILL matches and 1–3-token noun chunks of the resume.
- **Implemented:** K_res (used by κ and K1–K4) is built from `keyword_source_text`: (1) the contact section is dropped; (2) the candidate's name tokens are removed wherever they re-occur, together with e-mail addresses, links and phone numbers (exact string operations); (3) the text of PERSON entities that spaCy finds in that already name-free text is removed (other people's names), except on section-header lines. The candidate's name tokens come from the contact-section PERSON entities or, if the NER finds none there, from the first contact line when it looks like a name (1–4 words of letters only). Resume titles used by K3 also have the name tokens removed.
- **Why:** so that a candidate's name or contact details can never change κ, K1–K4 or A. The NER is run only after the name is removed because spaCy is context-sensitive: on the original text the name changes which other words are tagged PERSON (observed: the header "SUMMARY" was tagged PERSON right before "Pooja Singh" but not before "Ananya Rao").
- **Impact:** κ, K1–K4 and A are exactly invariant to the name (tested for all 72 names in `variants.yaml`, with the name also repeated in the summary; the fairness audit now asserts zero name effect). Words in the contact section (e.g. a city) no longer count as resume keywords. Known limits: the candidate's name is recognised only through the contact section; F3 (PDF character count) and F4 (DOCX word count) count every character/word of the document, so a name of different length could matter only exactly at those thresholds; the LLM advice prompt still receives the full resume text.

### B-Study-2. Delete vs withdraw in study mode (Phase P13.3)
- **Implemented:** in study mode the Report page shows "Delete this working copy" (the earlier deletion; the study copy stays) and "Withdraw from the study" instead of the single "Delete my data". Withdrawal in the app only records a request (participant ID + date) via `POST /api/sessions/{sid}/withdrawal-request` (409 for non-study sessions) in `data/eval/withdrawal_requests.csv`; the deletion itself stays with `study_tools withdraw`, which keeps the lock-date rule in one place. Study mode is decided by the session having a participant ID. The lock date shown in the confirmation comes from `GET /api/config` (`study.analysis_lock_date`); without one, the text says "before the analysis lock date". Repeated requests are each recorded; `withdraw` removes the participant's request rows with the rest of their data.

### B-Stats-3. GPL-free reliability statistics (Phase P13.4)
- **Implemented:** pingouin (GPL-3.0) and krippendorff (GPL-3.0-or-later) were removed. `eval/reliability.py` computes ICC(A,1) and ICC(A,k) (Shrout & Fleiss ICC(2,1)/ICC(2,k), two-way random effects, absolute agreement) from the two-way ANOVA mean squares, with the McGraw & Wong (1996) case-2A confidence interval, and Krippendorff's α (nominal, ordinal, interval, ratio) from the coincidence matrix (Krippendorff 2011). Repeated ratings of a target by the same rater are averaged and incomplete targets dropped, as before.
- **Verification:** Shrout & Fleiss (1979) Table 2 gives ICC(2,1) = .29 and ICC(2,4) = .62, Krippendorff (2011) gives α = .743/.815/.849/.797 (nominal/ordinal/interval/ratio) and .095 — these published values are printed to 2–3 decimals, so they are matched at that precision; the 1e-6 requirement is met against an independent exact rational computation from the definitions (e.g. ICC(2,1) = 184/635 for Table 2; α = 2/21 for the binary example; agreement to 1e-12) and against the outputs of the removed libraries on the 17 ICC and 1 α inputs produced by the existing test fixtures plus seeded data (agreement to 1e-6; pingouin printed its CIs rounded to two decimals, so CIs are compared after that rounding).
- **Behaviour differences (both are corrections):** (1) when every rating is identical there is no variance and the ICC is 0/0 — the new code returns NaN; pingouin returned 0.9999999999999999 from floating-point noise (one existing fixture: identical SCS across repeated LLM runs). `llm_reliability.py` now checks "no variance" exactly (`nunique() > 1`) instead of `std() > 0`, which a float std of 1e-17 had passed. (2) When the residual mean square is exactly 0, the CI uses the limit of the Satterthwaite degrees of freedom (v → k − 1) instead of a value produced by rounding noise; on the affected fixture the result equals pingouin's to the printed precision.
- **Copyleft check:** `scripts/third_party_notices.py` now reads every distribution metadata file in site-packages (direct, transitive and vendored; independent of what is importable) and every npm package for GPL/LGPL/AGPL licence metadata. **No strong copyleft (GPL/AGPL) remains.** One weak-copyleft (LGPLv3) component is reported by name: `autocommand` 2.2.2, vendored inside setuptools (MIT), which spaCy, thinc and textstat require; RecruitBot does not import it (checked). A first version of the scan used `importlib.metadata.distributions()` and missed it outside the test process — fixed before commit. `text-unidecode` (needed only by the Kaggle CLI that downloads the P14 data) is offered under "GPL or GPLv2+, or Artistic License" (its LICENSE.txt) and is used under the Artistic License. pyphen (a transitive dependency of textstat, used for ATS criterion L4) lists GPL 2.0+/LGPL 2.1+/MPL 1.1 as a tri-licence choice and is used under MPL 1.1; the en_US dictionary it loads is BSD-style (checked by hand from its LICENSE and README files).

### B-LLM-4. One retry after an Ollama server error (Phase P13 acceptance)
- **Observed:** twice during full test runs on the development laptop, Ollama 0.12.0's model runner crashed while loading the model (`llama runner terminated`, exit status 0xc0000409, HTTP 500; partial GPU offload) and Ollama restarted it on the next request. RecruitBot reported each as a structured provider error, as designed.
- **Implemented:** `OllamaProvider.complete` retries **once** after an HTTP 5xx from Ollama (2 s wait; same prompt, seed and temperature, so the retried call is equivalent). 4xx errors, connection errors (Ollama not running) and a second 5xx are not retried and still give a structured failure. Each retry is logged (no content) and recorded as `server_error_retries` in the call metadata of `llm_calls.jsonl`.
- **Impact:** a participant's request no longer fails because of a single runner crash; nothing is hidden (the retry is logged per call). Latency of a retried call includes the wait.

### B-Public-1. Public-data evaluation choices (Phase P14)
- **Datasets** (licences read on the source pages and in the Kaggle API metadata; details, versions and SHA-256 hashes in `data/eval/public/SOURCE.md`): resumes = Kaggle "Resume Dataset" (snehaanbhawal; 2,484 PDFs; CC0 as declared by the uploader, scraped LiveCareer example resumes — upstream rights not verifiable); job postings = EMSCAD (Kaggle mirror shivamb; CC0; non-fraudulent postings only; the original site could not be reached). The author delegated the choice between these options; both caveats are disclosed in `RESULTS_FOR_PAPER.md`.
- **NER not run:** the DataTurks resume NER dataset states its licence as "Unknown"; the MIT-licensed alternatives document neither human annotation nor the source of the resumes. Under the "human labels + clear licence" rule no dataset qualified, so no NER/parser accuracy is reported.
- **Ground truth** is the dataset's own resume category (objective metadata) via a title→category keyword table fixed in `docs/ANALYSIS_PLAN_P14.md` before selection; one label source (`rater_id = category_label`), so Krippendorff's α is not computed. The table admits loosely related titles (reported as a limitation, not changed after seeing them).
- **Pools:** 5 same-category + 15 other-category resumes per JD (the instructions fixed the pool size, not the split; chosen in the plan before data).
- **Harness additions** (all tested): `data/eval/public/NOT_RUN.yaml` lets `make reproduce DATA=...` record analyses that are deliberately not run, with their reasons, while every other missing input still fails loudly; `ablations.py` records its interview parts as not run only when the interview study is listed there; `fairness_audit.py` accepts `consent.csv` rows with `source=public`, an optional `pairs.csv` (each resume scored only against the JDs of its own category) and an optional `settings.yaml` that switches the interview-stage check off with a stated reason; new `eval/latency_eval.py` (per-stage latency, one fresh session cache per pair as in the API) and `eval/public_data.py` (download, SHA-256, plan-exact selection) and `eval/results_for_paper.py` (every number read from results files).
- **Kaggle CLI** (Apache-2.0) added as a development dependency for the download; its dependency `text-unidecode` is used under the Artistic License (see B-Stats-3).
- **Run:** reported run `20261006T203526Z-aacd183d` (clean commit `8c40c11`); a first run was aborted because the tree was modified while it ran (see the plan's execution notes).

### B-Public-2. Phase P14b additions
- Requested by the author **after** the first-run results were seen; specified in a dated plan section before computing and run on the same data and seeds. Score distributions are reported by relevance (grade > 0 vs 0), identical to same/other category for these 0/1 labels. Matching additions for the existing run come from `eval/matching_addons.py` (the same functions are now part of `matching_eval`). The college-effect analysis recomputes the 250 changed pairs plus a random sample of 100 unchanged ones (not all 2,655), as fixed in the plan. The explanation of the largest change (a keyword outside the institution name dropping out) is an inference consistent with the P12.1 noun-chunking finding, worded as such.

### B-Public-3. Phase P15 (second revision)
- Plan `docs/ANALYSIS_PLAN_P15.md` committed before any analysis (`5541b44`); code committed before the run (`80287bd`); reported run `20261208T061358Z-a9fef9cf` (clean tree).
- Larger benchmark: 24-row title table (rows 1-6 = P14), 21 categories kept, 210 postings, none shared with P14; pools of 5 + 15 reuse resumes (2,032 distinct resumes over 4,200 pairs, max 7 appearances). Unique pools were not possible and are reported as such.
- Extended fairness audit on the P14 fairness sample; attributes the resumes do not contain (race/ethnicity, religion, caste, disability, marital status, nationality/visa, date of birth, photograph) are listed as not applied, with reasons, rather than inserted.
- Opt-in ATS feature cache (`ATSScorer(cache=True)`) used for speed in the fairness extension; a test checks it gives identical scores.
- Readiness threshold not recalibrated (no human data).

# Paper vs. implementation deviations

Every difference between the research paper and this implementation. Each entry gives the requirement, what
was done instead, why, and the impact on the paper's claims. Part A lists the deviations already known in spec
Section 19. Part B lists deviations and interpretation decisions introduced during the build.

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
- **Implemented:** see Part B, entry B-Interview-1 (filled in at Phase P5).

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

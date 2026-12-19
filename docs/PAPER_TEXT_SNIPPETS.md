# Text snippets for the paper (addendum 12.5)

Drafts for the authors to adapt. Placeholders are in square brackets; replace them before submission.

## Acknowledgments (required attribution)

> This work was built with Meta Llama 3. Meta Llama 3 is licensed under the Meta Llama 3 Community License,
> Copyright © Meta Platforms, Inc. All Rights Reserved.

The wording "Built with Meta Llama 3" was checked against the licence text served by Ollama for the pinned model
(`llama3:8b-instruct-q4_K_M`, digest `9b8f3f3385bff4774daf0f2689af7563cc9cd7f9571ffa8aafbc2cc53ff3cb86`); the
licence asks that this phrase be displayed prominently, which the README and the application footer also do.

## Code and data availability

> The RecruitBot source code — the five-stage pipeline, the curated lexicons (section headers, skills, synonyms,
> action and impact verbs, hedge and filler lexicons, degree patterns, company gazetteer, JD boilerplate patterns,
> behavioral question bank), all LLM prompts and their paraphrased variants, the configuration file, the
> pre-declared hypotheses, the fairness-audit substitution sets, the evaluation and study scripts, and the synthetic
> test fixtures — is released under the Apache License 2.0 at https://github.com/mainyahakarajahoon/recruitbot and archived at [DOI]. Every reported
> number can be regenerated with `make reproduce`; each result carries its run ID, git commit, configuration hash and
> the SHA-256 hashes of its input files.
>
> Participant data are not released: resumes, typed interview answers, background questionnaires, recruiter and
> human ratings, session logs and the participant-flow records contain personal information, and participants
> consented to their use for this study only. Released materials contain only synthetic data. [If the ethics
> committee approves sharing de-identified aggregate results, state where and under which conditions.]

## Notes for the methods section

- Describe SKILL and DEGREE as lexicon (entity-ruler) matches and the NER equation as a simplification
  (`docs/PAPER_DEVIATIONS.md`, A1–A2).
- Report BERTScore as "semantic similarity to the reference answer".
- State that the improvement in the ATS score A is partly endogenous; recruiter ratings are the independent measure.
- Report latency only together with the hardware recorded in the run manifest.
- Describe the system as "local/offline by default"; do not claim a privacy guarantee.

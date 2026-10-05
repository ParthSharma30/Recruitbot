# Annotation and rating guide

This guide is for the people who create the gold data and ratings used in the evaluation (spec 15.1–15.4).
Annotate independently; do not discuss items with other annotators until adjudication.

## A. Entity annotation (NER, spec 15.1)

**Material.** Each document is the text RecruitBot's parser extracted from one resume (`ner_gold/texts/`), loaded
into Label Studio (`label_studio_tasks.json` + `label_studio_config.xml`) or doccano (`doccano.jsonl`). Annotate
the text exactly as shown, even if extraction changed the layout. Never edit the text.

**Labels.** Mark every mention, as a contiguous span:

| Label | Mark | Do not mark |
|---|---|---|
| **ORG** | Employers, clients, universities, schools, certifying bodies as named ("Infosys", "IIT Bombay", "AWS" *only when it is the company, e.g. "AWS Certified" issuer*) | Teams or departments without a proper name ("data team") |
| **DATE** | Dates and date ranges as written: "Jan 2020", "2019", "03/2021 – Present" (one span per range) | Durations without a date ("3 years") — mark as DATE only if they are a date expression in the text, e.g. "since 2019" → "2019" |
| **GPE** | Cities, states, countries ("Bengaluru", "India") | Company names that look like places when used as employers (those are ORG) |
| **PERSON** | People's names, including the candidate's | Job titles |
| **SKILL** | Technical, analytical, domain and soft skills, tools, languages, frameworks ("Python", "CI/CD", "stakeholder management") | Generic words ("experience", "work") |
| **DEGREE** | Degrees and diplomas as written ("B.Tech", "Master of Science", "MBA", "Diploma in Mechanical Engineering") | The field of study on its own ("Computer Science") |

**Span rules.**
- Do not include surrounding punctuation, bullets or whitespace; include internal punctuation ("B.Tech", "Node.js").
- Prefer the longest correct span ("Master of Science", not "Master").
- Lists: annotate each item separately ("Python, SQL" → two SKILL spans).
- When unsure between two labels, choose the one in the table that best fits and add a comment for adjudication.

**Sections.** For each document, record the line number (0-based, as shown in the text) and canonical section of
every section header line (e.g. "WORK HISTORY" → `experience`). Canonical names: contact, summary, objective,
experience, education, skills, projects, certifications, awards, publications, volunteering, leadership,
activities, languages, interests, references, coursework, research, achievements, training.

**Adjudication.** A third person (or both annotators together) resolves every disagreement into
`ner_gold/adjudicated/`. Keep the individual annotations unchanged: they are used for Cohen's κ.

## B. Relevance judgments (matching, spec 15.2)

For each job description, read every resume in its pool and assign one grade:
- **2 — highly relevant:** you would shortlist this candidate for an interview for this job;
- **1 — relevant:** partially matches; you might consider them;
- **0 — not relevant.**
Judge fit to the job, not resume formatting. Record `rater_id, jd_id, res_id, grade` in `judgments.csv`.

## C. Recruiter ratings (resume study, spec 15.3)

You receive blinded resumes (file names like `R175f0cd2.pdf`) and the target role. Rate each resume 1–10 for how
strong an application it is for that role (1 = would reject, 10 = outstanding). You will not know which resumes are
originals and which are revised versions; do not try to find out. Record `rater_id, file_id, rating_1_10`.

## D. Interview answer ratings (interview study, spec 15.4)

You receive answers without any information about the participant, the study group or the session. For each
answer, rate 1–10:
- **structure** — clear Situation, Task, Action and Result (for non-behavioral questions: a logical structure);
- **relevance** — answers the question that was asked;
- **specificity** — concrete details, numbers, named tools and outcomes;
- **confidence** — direct language, few hedges ("maybe", "I think") or fillers ("um", "you know");
- **overall** — overall quality of the answer for a job interview.
Rate each answer on its own; do not compare answers with each other. Record the scores in the provided template.

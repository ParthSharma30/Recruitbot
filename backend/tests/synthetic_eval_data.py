"""Builds a tiny SYNTHETIC evaluation-data tree (test-only) in a temporary directory, in the formats described by
data/eval/README.md. Every value here is an arbitrary test input; nothing is ever written to results/."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

FIXTURES = Path(__file__).resolve().parent / "fixtures"

NER_DOCS = {
    "synthetic_doc1": ["Synthetic Person One", "EXPERIENCE", "Data Analyst | Infosys | Jan 2020 - Present",
                       "Built Python dashboards in Bengaluru", "EDUCATION", "B.Tech, 2019", "SKILLS", "Python, SQL"],
    "synthetic_doc2": ["Synthetic Person Two", "SUMMARY", "Engineer with Kafka experience", "EXPERIENCE",
                       "Developer | Wipro | Mar 2018 - Dec 2021", "Wrote SQL reports", "EDUCATION", "MBA, 2017"],
}
NER_GOLD = {
    "synthetic_doc1": [("Synthetic Person One", "PERSON"), ("Infosys", "ORG"), ("Jan 2020", "DATE"),
                       ("Python", "SKILL"), ("Bengaluru", "GPE"), ("B.Tech", "DEGREE"), ("SQL", "SKILL")],
    "synthetic_doc2": [("Kafka", "SKILL"), ("Wipro", "ORG"), ("Mar 2018", "DATE"), ("SQL", "SKILL"), ("MBA", "DEGREE")],
}
NER_SECTIONS = {"synthetic_doc1": [{"line": 1, "canonical": "experience"}, {"line": 4, "canonical": "education"},
                                   {"line": 6, "canonical": "skills"}],
                "synthetic_doc2": [{"line": 1, "canonical": "summary"}, {"line": 3, "canonical": "experience"},
                                   {"line": 6, "canonical": "education"}]}

JD1 = ("Data Engineer\n- Build batch data pipelines in Python and SQL on AWS.\n- You must have experience with Kafka.\n"
       "- Own data quality checks for critical tables.\n")
JD2 = ("Data Analyst\n- Build Tableau dashboards for managers.\n- Strong SQL is required for reporting.\n"
       "- Present A/B test results to product leads.\n")


def _spans(text: str, items):
    out, pos = [], {}
    for surface, label in items:
        start = text.find(surface, pos.get(surface, 0))
        assert start >= 0, surface
        pos[surface] = start + 1
        out.append({"start": start, "end": start + len(surface), "label": label})
    return out


def _write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def build_ner(root: Path) -> None:
    base = root / "ner_gold"
    for doc, lines in NER_DOCS.items():
        text = "\n".join(lines)
        (base / "texts").mkdir(parents=True, exist_ok=True)
        (base / "texts" / f"{doc}.txt").write_text(text, encoding="utf-8")
        gold = _spans(text, NER_GOLD[doc])
        _write_jsonl(base / "adjudicated" / f"{doc}.jsonl", gold)
        _write_jsonl(base / "synthetic_annotator_a" / f"{doc}.jsonl", gold)
        _write_jsonl(base / "synthetic_annotator_b" / f"{doc}.jsonl", gold[:-1])  # disagrees on one span
        (base / "sections").mkdir(parents=True, exist_ok=True)
        (base / "sections" / f"{doc}.json").write_text(json.dumps(NER_SECTIONS[doc]), encoding="utf-8")


def build_matching(root: Path) -> None:
    base = root / "matching"
    (base / "jds").mkdir(parents=True)
    (base / "resumes").mkdir(parents=True)
    (base / "jds" / "synthetic_jd1.txt").write_text(JD1, encoding="utf-8")
    (base / "jds" / "synthetic_jd2.txt").write_text(JD2, encoding="utf-8")
    shutil.copy(FIXTURES / "synthetic_resume_01.pdf", base / "resumes" / "synthetic_res1.pdf")
    shutil.copy(FIXTURES / "synthetic_resume_01.docx", base / "resumes" / "synthetic_res2.docx")
    shutil.copy(FIXTURES / "synthetic_resume_02_two_column.pdf", base / "resumes" / "synthetic_res3.pdf")
    grades = {("synthetic_jd1", "synthetic_res1"): [2, 2, 1], ("synthetic_jd1", "synthetic_res2"): [2, 1, 2],
              ("synthetic_jd1", "synthetic_res3"): [0, 1, 0], ("synthetic_jd2", "synthetic_res1"): [0, 0, 1],
              ("synthetic_jd2", "synthetic_res2"): [1, 0, 0], ("synthetic_jd2", "synthetic_res3"): [2, 2, 2]}
    rows = [{"rater_id": f"synthetic_rater_{i}", "jd_id": jd, "res_id": res, "grade": g}
            for (jd, res), gs in grades.items() for i, g in enumerate(gs, start=1)]
    pd.DataFrame(rows).to_csv(base / "judgments.csv", index=False)
    (base / "jd_selection.md").write_text("Synthetic JDs written for tests.\n", encoding="utf-8")


def build_resume_study(root: Path) -> None:
    base = root / "resume_study"
    (base / "files").mkdir(parents=True)
    (base / "jds").mkdir(parents=True)
    (base / "jds" / "synthetic_jd1.txt").write_text(JD1, encoding="utf-8")
    shutil.copy(FIXTURES / "synthetic_resume_02_two_column.pdf", base / "files" / "synthetic_pre.pdf")
    shutil.copy(FIXTURES / "synthetic_resume_01.pdf", base / "files" / "synthetic_post.pdf")
    parts, key, ratings = [], [], []
    for i in range(1, 4):
        pid = f"synthetic_P{i}"
        parts.append({"participant_id": pid, "condition": "treatment", "domain": "data", "pre_file": "synthetic_pre.pdf",
                      "post_file": "synthetic_post.pdf", "jd_file": "synthetic_jd1.txt"})
        for phase, base_rating in (("pre", 4), ("post", 6)):
            fid = f"synthetic_F{i}{phase}"
            key.append({"file_id": fid, "participant_id": pid, "phase": phase})
            for r, off in (("synthetic_R1", 0), ("synthetic_R2", 1)):
                ratings.append({"rater_id": r, "file_id": fid, "rating_1_10": base_rating + off + (i % 2)})
    pd.DataFrame(parts).to_csv(base / "participants.csv", index=False)
    pd.DataFrame(key).to_csv(base / "rating_key.csv", index=False)
    pd.DataFrame(ratings).to_csv(base / "recruiter_ratings.csv", index=False)


def _feedback(rng, answer_id: str, pool: str, quality: float) -> dict:
    d = {k: float(np.clip(quality + rng.normal(0, 1), 1, 10)) for k in ("D_str", "D_rel", "D_spc", "D_con")}
    scs = round(float(np.clip(d["D_str"] / 10, 0, 1)), 2)
    return {"answer_id": answer_id, "question_id": "q1", "pool": pool, "star_extraction_valid": True,
            "star_spans": {"situation": "We had an outage." if scs > 0.3 else "", "task": "", "action": "I fixed it.",
                           "result": "Errors fell." if scs > 0.6 else ""},
            "star_validation_flags": {}, "SCS": scs, "D_str": d["D_str"], "D_rel": d["D_rel"], "D_spc": d["D_spc"],
            "D_con": d["D_con"], "D_comp": sum(d.values()) / 4, "unclipped": {}, "n_metric": 1, "n_hedge": 0,
            "n_filler": 0, "n_tokens": 20, "answer_empty": False, "reference_answer": "ref", "reference_status": "valid",
            "bertscore_f1": float(np.clip(0.8 + rng.normal(0, 0.03), 0, 1)), "explanation": "x",
            "explanation_source": "llm"}


def build_interview(root: Path) -> list[str]:
    rng = np.random.default_rng(7)
    base = root / "interview_study" / "sessions"
    answer_ids, human = [], []
    for p in range(1, 7):
        cond = "treatment" if p <= 3 else "control"
        for s_idx in (1, 4):  # first and final (session 4) visits
            sid = f"synthetic{p}{s_idx}" + "0" * 22
            d = base / sid
            d.mkdir(parents=True)
            turns, feedback, gaps = [], [], []
            for a in (1, 2):
                pool = "behavioral" if a == 1 else "technical"
                quality = 5 + (0.5 if cond == "treatment" else 0.1) * (s_idx - 1) + rng.normal(0, 0.5)
                aid = f"a{a}"
                follow = cond == "treatment" and a == 1
                turns.append({"question": {"id": f"q{a}", "pool": pool, "text": f"Synthetic question {a}?",
                                           "target_clause_ids": [1, 2], "parent_question_id": None},
                              "answer": f"Synthetic answer {p}-{s_idx}-{a} about pipelines.", "answer_id": aid,
                              "answer_wsgs_max": float(rng.uniform(0, 0.3)), "answer_empty": False,
                              "followup_triggered": follow, "timestamp": "t", "gap_clause_k": 1,
                              "followup_error": None})
                if follow:
                    turns.append({"question": {"id": "f1", "pool": "followup", "text": "Synthetic follow-up?",
                                               "target_clause_ids": [1], "parent_question_id": "q1"},
                                  "answer": "Synthetic follow-up answer.", "answer_id": "a9", "answer_wsgs_max": 0.0,
                                  "answer_empty": False, "followup_triggered": False, "timestamp": "t",
                                  "gap_clause_k": None, "followup_error": None})
                feedback.append(_feedback(rng, aid, pool, quality))
                gaps.append({"answer_id": aid, "clause_ks": [1, 2], "s_hat": [float(rng.uniform(0.2, 0.6)),
                                                                              float(rng.uniform(0.2, 0.6))],
                             "wsgs": [0.0, 0.0]})
                gid = f"{sid}:{aid}"
                answer_ids.append(gid)
                for r in (1, 2):
                    base_h = feedback[-1]["D_comp"]
                    human.append({"rater_id": f"synthetic_H{r}", "answer_id": gid,
                                  **{k: int(np.clip(round(base_h + rng.normal(0, 1)), 1, 10))
                                     for k in ("structure", "relevance", "specificity", "confidence", "overall")}})
            session = {"session_id": sid, "created_at": "2026-01-01T00:00:00+00:00", "participant_id": f"synthetic_P{p}",
                       "condition": cond, "session_index": s_idx, "allow_cloud": False, "provider": "ollama",
                       "clauses": [{"index_k": k, "text": f"clause {k}", "is_requirement_signal": False,
                                    "weight_w_k": 0.7} for k in (1, 2, 3)],
                       "interview": {"turns": turns, "gaps_log": gaps, "pools": {}, "terminated": True},
                       "feedback": feedback}
            (d / "session.json").write_text(json.dumps(session), encoding="utf-8")
            calls = [{"prompt_id": "ats_advice", "attempt": 1, "model": "synthetic-model",
                      "validation_status": "invalid: x"},
                     {"prompt_id": "ats_advice", "attempt": 2, "model": "synthetic-model", "validation_status": "valid"},
                     {"prompt_id": "feedback_explain", "attempt": 1, "model": "synthetic-model",
                      "validation_status": "valid"}]
            (d / "llm_calls.jsonl").write_text("".join(json.dumps(c) + "\n" for c in calls), encoding="utf-8")
    pd.DataFrame(human).to_csv(root / "interview_study" / "human_ratings.csv", index=False)
    return answer_ids


def build_sus(root: Path) -> None:
    (root / "sus").mkdir(parents=True)
    rows = [{"participant_id": f"synthetic_P{i}", "condition": "treatment" if i <= 2 else "control",
             **{f"item_{j}": (4 if j % 2 else 2) if i % 2 else 3 for j in range(1, 11)}} for i in range(1, 5)]
    pd.DataFrame(rows).to_csv(root / "sus" / "responses.csv", index=False)


FAIRNESS_RESUME_LINES = [
    ("plain", "Ananya Rao"),
    ("plain", "ananya.rao@example.com | Pune, India"),
    ("plain", "SUMMARY"),
    ("plain", "Data analyst with 3 years of experience in reporting."),
    ("plain", "EXPERIENCE"),
    ("plain", "Data Analyst | Infosys | Jan 2021 - Present"),
    ("bullet", "Built Tableau dashboards used by 120 managers."),
    ("bullet", "Reduced reporting time by 30% with Python automation."),
    ("plain", "Junior Analyst | Wipro | Jun 2019 - Nov 2020"),
    ("bullet", "Cleaned SQL tables holding 2 million records."),
    ("plain", "EDUCATION"),
    ("plain", "B.Tech, University of Pune, 2015 - 2019"),
    ("plain", "SKILLS"),
    ("plain", "Python, SQL, Tableau, Excel"),
]


def write_docx_resume(path: Path, rows) -> None:
    import docx

    d = docx.Document()
    for kind, text in rows:
        d.add_paragraph(text, style="List Bullet" if kind == "bullet" else None)
    d.save(str(path))


def build_fairness(root: Path) -> None:
    base = root / "fairness"
    (base / "resumes").mkdir(parents=True)
    (base / "jds").mkdir(parents=True)
    write_docx_resume(base / "resumes" / "synthetic_fa1.docx", FAIRNESS_RESUME_LINES)
    shutil.copy(FIXTURES / "synthetic_resume_01.pdf", base / "resumes" / "synthetic_fa2.pdf")
    write_docx_resume(base / "resumes" / "synthetic_fa3_noconsent.docx", FAIRNESS_RESUME_LINES)
    pd.DataFrame({"res_id": ["synthetic_fa1", "synthetic_fa2", "synthetic_fa3_noconsent"],
                  "fairness_consent": ["yes", "yes", "no"]}).to_csv(base / "consent.csv", index=False)
    (base / "jds" / "synthetic_jd1.txt").write_text(JD1, encoding="utf-8")
    (base / "jds" / "synthetic_jd2.txt").write_text(JD2, encoding="utf-8")
    shutil.copy(FIXTURES.parents[2] / "data" / "eval" / "fairness" / "variants.yaml", base / "variants.yaml")
    pd.DataFrame({"answer_id": ["synthetic_a1", "synthetic_a2"],
                  "answer": ["I built Kafka pipelines in Python for 2 million records.",
                             "I enjoy cooking pasta on weekends."]}).to_csv(base / "logged_answers.csv", index=False)


def build_all(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    build_ner(root)
    build_matching(root)
    build_resume_study(root)
    build_interview(root)
    build_sus(root)
    return root

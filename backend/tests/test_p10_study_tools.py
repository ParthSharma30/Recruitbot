"""Phase P10: study tools — assignment, blinded rating/answer packets, annotation export/import."""

from __future__ import annotations

import json
import shutil

import docx
import pandas as pd
import pytest
from synthetic_eval_data import build_interview, build_resume_study

from eval import study_tools as T
from eval.common import DataMissingError
from eval.ner_eval import load_spans

SEED = 12345


def test_assign_is_seeded_and_balanced(tmp_path):
    src = tmp_path / "participants.csv"
    pd.DataFrame({"participant_id": [f"synthetic_P{i}" for i in range(1, 12)]}).to_csv(src, index=False)
    a = pd.read_csv(T.assign(src, tmp_path / "a", SEED))
    b = pd.read_csv(T.assign(src, tmp_path / "b", SEED))
    assert a.equals(b)
    counts = a["condition"].value_counts()
    assert set(counts.index) == {"treatment", "control"} and abs(counts["treatment"] - counts["control"]) <= 1
    c = pd.read_csv(T.assign(src, tmp_path / "c", SEED + 1))
    assert not a.equals(c)  # a different seed gives a different allocation


def test_assign_rejects_duplicates(tmp_path):
    src = tmp_path / "p.csv"
    pd.DataFrame({"participant_id": ["x", "x"]}).to_csv(src, index=False)
    with pytest.raises(DataMissingError):
        T.assign(src, tmp_path / "o", SEED)


def test_rating_packets_are_blinded_with_separate_key(tmp_path):
    data = tmp_path / "data"
    build_resume_study(data)
    study = data / "resume_study"
    # add a DOCX with identifying metadata to check that it is cleared
    d = docx.Document()
    d.add_paragraph("Synthetic resume text")
    d.core_properties.author = "Synthetic Person Name"
    d.save(str(study / "files" / "synthetic_post.docx"))
    parts = pd.read_csv(study / "participants.csv")
    parts.loc[0, "post_file"] = "synthetic_post.docx"
    parts.to_csv(study / "participants.csv", index=False)

    key_path = T.make_rating_packets(study, tmp_path / "out", SEED, n_packets=2)
    key = pd.read_csv(key_path)
    assert len(key) == 6 and set(key["phase"]) == {"pre", "post"}
    assert key_path.parent.name == "KEY_do_not_share"
    packets = tmp_path / "out" / "packets_for_raters"
    shared = [p for p in packets.rglob("*") if p.is_file()]
    names = " ".join(p.name for p in shared)
    assert "synthetic_P" not in names and "pre" not in names.replace("packet", "") and "post" not in names
    for p in shared:
        if p.suffix in (".csv", ".txt"):
            assert "synthetic_P" not in p.read_text(encoding="utf-8")
    blinded_docx = [p for p in shared if p.suffix == ".docx"]
    assert blinded_docx and docx.Document(str(blinded_docx[0])).core_properties.author == ""
    assert (packets / "ANONYMIZATION_NOTES.txt").is_file()  # PDFs flagged for manual metadata check
    again = pd.read_csv(T.make_rating_packets(study, tmp_path / "out2", SEED, n_packets=2))
    assert again.equals(key)  # deterministic


def test_answer_packets_hide_condition_and_session(tmp_path):
    data = tmp_path / "data"
    build_interview(data)
    key_path = T.make_answer_packets(data / "interview_study" / "sessions", tmp_path / "out", SEED)
    packet = pd.read_csv(tmp_path / "out" / "answers_for_raters.csv")
    assert {"condition", "session_index", "participant_id"}.isdisjoint(packet.columns)
    assert {"answer_id", "question", "answer", "structure", "overall"} <= set(packet.columns)
    key = pd.read_csv(key_path)
    assert set(key["answer_id"]) == set(packet["answer_id"]) and {"condition", "session_index"} <= set(key.columns)


def test_import_label_studio_and_doccano(tmp_path):
    texts = tmp_path / "texts"
    texts.mkdir()
    (texts / "synthetic_doc.txt").write_text("Python at Infosys", encoding="utf-8")
    ls = [{"data": {"doc_id": "synthetic_doc", "text": "Python at Infosys"},
           "annotations": [{"result": [{"value": {"start": 0, "end": 6, "labels": ["SKILL"]}},
                                       {"value": {"start": 10, "end": 17, "labels": ["ORG"]}}]}]}]
    (tmp_path / "ls.json").write_text(json.dumps(ls), encoding="utf-8")
    out = T.import_annotations(tmp_path / "ls.json", "synthetic_annotator_a", texts, tmp_path / "gold")
    assert load_spans(out / "synthetic_doc.jsonl") == [(0, 6, "SKILL"), (10, 17, "ORG")]
    (tmp_path / "dc.jsonl").write_text(json.dumps({"doc_id": "synthetic_doc", "text": "Python at Infosys",
                                                   "label": [[0, 6, "SKILL"]]}) + "\n", encoding="utf-8")
    out = T.import_annotations(tmp_path / "dc.jsonl", "synthetic_annotator_b", texts, tmp_path / "gold")
    assert load_spans(out / "synthetic_doc.jsonl") == [(0, 6, "SKILL")]
    (tmp_path / "bad.jsonl").write_text(json.dumps({"doc_id": "synthetic_doc", "label": [[0, 6, "PRODUCT"]]}) + "\n",
                                        encoding="utf-8")
    with pytest.raises(DataMissingError):
        T.import_annotations(tmp_path / "bad.jsonl", "x", texts, tmp_path / "gold")
    (tmp_path / "oob.jsonl").write_text(json.dumps({"doc_id": "synthetic_doc", "label": [[0, 99, "SKILL"]]}) + "\n",
                                        encoding="utf-8")
    with pytest.raises(DataMissingError):
        T.import_annotations(tmp_path / "oob.jsonl", "x", texts, tmp_path / "gold")


def test_cli_fails_loudly(tmp_path, capsys):
    missing = tmp_path / "does_not_exist"  # found in the P10 dry run: used to raise a raw FileNotFoundError
    cases = [["make-answer-packets", "--sessions-dir", str(tmp_path), "--out", str(tmp_path / "o")],
             ["make-answer-packets", "--sessions-dir", str(missing), "--out", str(tmp_path / "o")],
             ["make-rating-packets", "--study-dir", str(missing), "--out", str(tmp_path / "o")],
             ["export-for-annotation", "--resumes", str(missing), "--out", str(tmp_path / "o")],
             ["import-annotations", "--export", str(missing / "x.json"), "--annotator", "a", "--texts", str(tmp_path),
              "--out", str(tmp_path / "o")],
             ["assign", "--participants", str(missing / "p.csv"), "--out", str(tmp_path / "o")]]
    for argv in cases:
        assert T.main(argv) == 2, argv
        assert "missing evaluation data" in capsys.readouterr().err


@pytest.mark.models
def test_export_for_annotation(tmp_path, fixtures_dir):
    resumes = tmp_path / "resumes"
    resumes.mkdir()
    shutil.copy(fixtures_dir / "synthetic_resume_01.pdf", resumes / "synthetic_r1.pdf")
    out = T.export_for_annotation(resumes, tmp_path / "out")
    text = (out / "ner_gold" / "texts" / "synthetic_r1.txt").read_text(encoding="utf-8")
    assert "Developed Python microservices" in text
    tasks = json.loads((out / "label_studio_tasks.json").read_text(encoding="utf-8"))
    assert tasks[0]["data"]["text"] == text
    assert json.loads((out / "doccano.jsonl").read_text(encoding="utf-8").splitlines()[0])["doc_id"] == "synthetic_r1"
    assert all(f'value="{lbl}"' in (out / "label_studio_config.xml").read_text() for lbl in
               ["ORG", "DATE", "GPE", "PERSON", "SKILL", "DEGREE"])

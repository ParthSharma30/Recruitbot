"""Addendum 12.6: study-data export before automatic deletion (contact stripping, SHA-256 verification, export log,
retention never deleting a study session without a verified export). Synthetic data only."""

from __future__ import annotations

import csv
import json
import logging
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from recruitbot.api.app import create_app
from recruitbot.config import load_config
from recruitbot.llm.call_log import CallLogger
from recruitbot.schemas import Entity, ParsedResume
from recruitbot.session_store import SessionStore
from recruitbot.stage1_parser.parser import extract_contact
from recruitbot.study_export import (
    REDACTED,
    StudyExportError,
    dir_sha256,
    export_log_path,
    export_session,
    export_verified,
    latest_export,
)

# invented contact details; the phone has a double space so the raw text differs from the stored (normalised) phone
LINES = ["Asha Example", "asha.example@example.com | +91 98765  43210 | linkedin.com/in/asha-example-synthetic",
         "EXPERIENCE", "Data Engineer, Acme Synthetic Ltd", "• Built Kafka pipelines in Python"]
CONTACT_STRINGS = ["asha.example@example.com", "98765", "43210", "linkedin.com/in/asha-example-synthetic"]


def _resume() -> ParsedResume:
    text = "\n".join(LINES)
    return ParsedResume(doc_id="synthetic_resume_x", file_type="pdf", page_count=1, page_count_estimated=False,
                        extracted_char_count=len(text), word_count=len(text.split()), file_format_valid=True,
                        lines=LINES, text=text, sections=[], bullets=[], experience_entries=[], fonts=[], warnings=[],
                        entities=[Entity(text="Asha Example", label="PERSON", start_char=0, end_char=12,
                                         section="contact", source="spacy_ner")],
                        contact=extract_contact(text))


@pytest.fixture
def cfg(tmp_path):
    return load_config(overrides={"privacy": {"sessions_dir": str(tmp_path / "sessions")},
                                  "study": {"eval_dir": str(tmp_path / "eval"),
                                            "flow_file": str(tmp_path / "eval" / "flow.csv"),
                                            "screening_log": str(tmp_path / "eval" / "screening_log.csv")}})


@pytest.fixture
def store(cfg):
    return SessionStore(cfg.path(cfg.privacy.sessions_dir))


def _study_session(store, participant_id="P07", study="interview", days_old=0):
    rec = store.create(participant_id=participant_id, study=study, condition="treatment", session_index=1)
    rec.resume = _resume()
    rec.jd_text = "Data Engineer\n- Build pipelines in Python."
    rec.created_at = (datetime.now(UTC) - timedelta(days=days_old)).isoformat()
    store.save(rec)
    logger = CallLogger(store.calls_path(rec.session_id))
    logger.log({"purpose": "ats_advice", "prompt": "Resume:\n" + rec.resume.text, "response": "{}"})
    logger.log({"purpose": "question", "prompt": "Ask about Kafka.", "response": "{\"question\": \"Why?\"}"})
    store.save_background(rec.session_id, participant_id, {"age_band": "18-24"})
    return rec


def _all_text(directory):
    return "".join(p.read_text(encoding="utf-8") for p in sorted(directory.iterdir()))


# ---------------------------------------------------------------------------------------------- export


def test_export_strips_contact_and_keeps_everything_else(cfg, store):
    rec = _study_session(store)
    assert rec.resume.contact.email and rec.resume.contact.phone and rec.resume.contact.links
    r = export_session(cfg, store, rec.session_id, "session_end")
    assert r.verified and r.path == cfg.path(cfg.study.eval_dir) / "interview_study" / "sessions" / rec.session_id
    assert {p.name for p in r.path.iterdir()} == {"session.json", "llm_calls.jsonl", "timings.json", "background.json"}
    text = _all_text(r.path)
    for s in CONTACT_STRINGS:
        assert s not in text, s
    assert REDACTED in text and "Asha Example" in text  # names stay (needed to redact answer packets later)
    out = json.loads((r.path / "session.json").read_text(encoding="utf-8"))
    assert out["resume"]["contact"] == {"email": None, "phone": None, "links": []}
    assert out["resume"]["lines"][1].count(REDACTED) == 3 and "@" not in out["resume"]["lines"][1]
    src = json.loads((store.dir(rec.session_id) / "session.json").read_text(encoding="utf-8"))
    for key in ("session_id", "participant_id", "study", "condition", "session_index", "jd_text", "consents"):
        assert out[key] == src[key]
    assert out["resume"]["lines"][2:] == src["resume"]["lines"][2:]
    # files without contact details are byte-identical; untouched log lines are byte-identical
    for name in ("timings.json", "background.json"):
        assert (r.path / name).read_bytes() == (store.dir(rec.session_id) / name).read_bytes()
    src_lines = (store.dir(rec.session_id) / "llm_calls.jsonl").read_text(encoding="utf-8").splitlines()
    out_lines = (r.path / "llm_calls.jsonl").read_text(encoding="utf-8").splitlines()
    assert out_lines[1] == src_lines[1] and out_lines[0] != src_lines[0]
    # the live session is unchanged
    assert "asha.example@example.com" in (store.dir(rec.session_id) / "session.json").read_text(encoding="utf-8")


def test_export_log_and_verification(cfg, store):
    rec = _study_session(store)
    r = export_session(cfg, store, rec.session_id, "session_end")
    with export_log_path(cfg).open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1 and rows[0]["verified"] == "true" and rows[0]["trigger"] == "session_end"
    assert rows[0]["sha256"] == dir_sha256(r.path) == r.sha256 and len(r.sha256) == 64
    assert rows[0]["source_sha256"] == dir_sha256(store.dir(rec.session_id))
    assert rows[0]["path"] == f"interview_study/sessions/{rec.session_id}" and rows[0]["participant_id"] == "P07"
    assert export_verified(cfg, store, rec.session_id) == (True, "")
    # a second export (e.g. after SUS) replaces the copy and adds a row
    export_session(cfg, store, rec.session_id, "sus")
    assert latest_export(cfg, rec.session_id)["trigger"] == "sus"
    assert len(list((cfg.path(cfg.study.eval_dir) / "interview_study" / "sessions").iterdir())) == 1
    assert not (cfg.path(cfg.study.eval_dir) / ".export_tmp").exists()


def test_resume_study_destination_and_refusals(cfg, store):
    rec = _study_session(store, participant_id="P11", study="resume")
    r = export_session(cfg, store, rec.session_id, "sus")
    assert r.path == cfg.path(cfg.study.eval_dir) / "resume_study" / "sessions" / rec.session_id
    plain = store.create()
    with pytest.raises(StudyExportError, match="not a study session"):
        export_session(cfg, store, plain.session_id, "session_end")
    with pytest.raises(StudyExportError, match="unknown export trigger"):
        export_session(cfg, store, rec.session_id, "whenever")
    no_study = store.create(participant_id="P12")
    with pytest.raises(StudyExportError, match="study is None"):
        export_session(cfg, store, no_study.session_id, "manual")


def test_export_verification_detects_changes(cfg, store):
    rec = _study_session(store)
    r = export_session(cfg, store, rec.session_id, "session_end")
    (r.path / "timings.json").write_text("[]tampered", encoding="utf-8")
    assert export_verified(cfg, store, rec.session_id) == (False, "exported copy no longer matches its SHA-256")
    export_session(cfg, store, rec.session_id, "manual")
    rec = store.load(rec.session_id)
    rec.sus = {"responses": [3] * 10, "score": 50.0}
    store.save(rec)
    assert export_verified(cfg, store, rec.session_id) == (False, "session changed after the last export")
    other = _study_session(store, participant_id="P08")
    assert export_verified(cfg, store, other.session_id) == (False, "never exported")


# ---------------------------------------------------------------------------------------------- retention


def test_retention_never_deletes_unexported_study_session(cfg, store, caplog):
    unexported = _study_session(store, participant_id="P01", days_old=40)
    exported = _study_session(store, participant_id="P02", days_old=40)
    changed = _study_session(store, participant_id="P03", days_old=40)
    plain = store.create()
    plain.created_at = (datetime.now(UTC) - timedelta(days=40)).isoformat()
    store.save(plain)
    fresh = _study_session(store, participant_id="P04", days_old=1)
    export_session(cfg, store, exported.session_id, "session_end")
    export_session(cfg, store, changed.session_id, "session_end")
    rec = store.load(changed.session_id)
    rec.sus = {"responses": [3] * 10, "score": 50.0}  # changed after its export: the change is not in data/eval yet
    store.save(rec)
    with caplog.at_level(logging.WARNING, logger="recruitbot.session_store"):
        removed = store.sweep_expired(30, export_verified=lambda sid: export_verified(cfg, store, sid))
    assert sorted(removed) == sorted([exported.session_id, plain.session_id])
    assert set(store.list_ids()) == {unexported.session_id, changed.session_id, fresh.session_id}
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any(unexported.session_id in w and "never exported" in w for w in warnings)
    assert any(changed.session_id in w and "changed after the last export" in w for w in warnings)
    assert all("asha" not in w.lower() for w in warnings)  # IDs only, no content
    # the export survives the deletion of the live session
    assert (cfg.path(cfg.study.eval_dir) / "interview_study" / "sessions" / exported.session_id).is_dir()


def test_retention_without_export_check_keeps_all_study_sessions(store, caplog):
    rec = _study_session(store, days_old=40)
    with caplog.at_level(logging.WARNING, logger="recruitbot.session_store"):
        assert store.sweep_expired(30) == []
    assert store.list_ids() == [rec.session_id]
    assert "no export check available" in caplog.text


def test_retention_keeps_unreadable_session(store, caplog):
    rec = store.create()
    path = store.dir(rec.session_id) / "session.json"
    path.write_text("{not json", encoding="utf-8")
    import os

    old = (datetime.now(UTC) - timedelta(days=40)).timestamp()
    os.utime(path, (old, old))
    with caplog.at_level(logging.WARNING, logger="recruitbot.session_store"):
        assert store.sweep_expired(30) == []
    assert "unreadable" in caplog.text and store.list_ids() == [rec.session_id]


def test_server_start_retention_uses_export_check(cfg, store):
    exported = _study_session(store, participant_id="P05", days_old=45)
    kept = _study_session(store, participant_id="P06", days_old=45)
    export_session(cfg, store, exported.session_id, "sus")
    with TestClient(create_app(cfg)):
        pass
    assert store.list_ids() == [kept.session_id]


# ---------------------------------------------------------------------------------------------- API


def test_api_exports_on_sus_and_requires_study(cfg, store):
    with TestClient(create_app(cfg)) as c:
        assert c.post("/api/sessions", json={"participant_id": "P09"}).status_code == 422
        sid = c.post("/api/sessions", json={"participant_id": "P09", "study": "resume"}).json()["session_id"]
        body = c.post(f"/api/sessions/{sid}/sus", json={"responses": [4, 2] * 5}).json()
        assert body["sus_score"] == 75.0 and body["study_export"]["verified"] is True
        assert latest_export(cfg, sid)["trigger"] == "sus"
        exported = json.loads((cfg.path(cfg.study.eval_dir) / "resume_study" / "sessions" / sid / "session.json")
                              .read_text(encoding="utf-8"))
        assert exported["sus"]["score"] == 75.0
        # non-study sessions are never exported and get no study_export key
        plain = c.post("/api/sessions", json={}).json()["session_id"]
        assert c.post(f"/api/sessions/{plain}/sus", json={"responses": [3] * 10}).json() == {"sus_score": 50.0}
        assert latest_export(cfg, plain) is None


def test_api_export_failure_is_reported_not_blocking(cfg, store, monkeypatch, caplog):
    import recruitbot.api.app as app_mod

    def boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(app_mod, "export_session", boom)
    with TestClient(create_app(cfg)) as c:
        sid = c.post("/api/sessions", json={"participant_id": "P10", "study": "interview"}).json()["session_id"]
        with caplog.at_level(logging.ERROR, logger="recruitbot.api"):
            r = c.post(f"/api/sessions/{sid}/sus", json={"responses": [3] * 10})
        assert r.status_code == 200 and r.json()["study_export"] == {"verified": False}
        assert "study export failed" in caplog.text
    assert export_verified(cfg, store, sid)[0] is False  # so retention keeps it


@pytest.mark.models
def test_api_exports_when_interview_ends(tmp_path, fixtures_dir):
    from test_p7_api import JD_TEXT, SMALL, SyntheticLLMServices

    cfg = load_config(overrides={"privacy": {"sessions_dir": str(tmp_path / "s")},
                                 "study": {"eval_dir": str(tmp_path / "eval")}, **SMALL})
    store = SessionStore(cfg.path(cfg.privacy.sessions_dir))
    with TestClient(create_app(cfg, SyntheticLLMServices(cfg, store))) as c:
        sid = c.post("/api/sessions", json={"participant_id": "P13", "study": "interview", "condition": "treatment",
                                            "session_index": 1}).json()["session_id"]
        pdf = (fixtures_dir / "synthetic_resume_01.pdf").read_bytes()
        parsed = c.post(f"/api/sessions/{sid}/resume",
                        files={"file": ("synthetic_resume_01.pdf", pdf, "application/pdf")}).json()
        assert parsed["contact"]["email"]
        assert c.post(f"/api/sessions/{sid}/jd", json={"jd_text": JD_TEXT}).status_code == 200
        assert c.post(f"/api/sessions/{sid}/analyze").status_code == 200
        q = c.post(f"/api/sessions/{sid}/interview/start").json()["question"]
        assert latest_export(cfg, sid) is None
        while q is not None:
            body = c.post(f"/api/sessions/{sid}/interview/answer",
                          json={"question_id": q["id"], "answer": "I built Kafka pipelines in Python for 2M rows."}
                          ).json()
            q = body["next_question"]
        assert body["terminated"]
        row = latest_export(cfg, sid)
        assert row["trigger"] == "session_end" and row["verified"] == "true"
        assert store.load(sid).ended_at is not None
        end = c.post(f"/api/sessions/{sid}/interview/end").json()
        assert end["study_export"]["verified"] is True
        dest = cfg.path(cfg.study.eval_dir) / "interview_study" / "sessions" / sid
        text = _all_text(dest)
        assert parsed["contact"]["email"] not in text
        assert parsed["contact"]["email"] in (store.dir(sid) / "llm_calls.jsonl").read_text(encoding="utf-8")
        for link in parsed["contact"]["links"]:
            assert link not in text
        out = json.loads((dest / "session.json").read_text(encoding="utf-8"))
        assert out["resume"]["contact"] == {"email": None, "phone": None, "links": []}
        assert len(out["interview"]["turns"]) == len(store.load(sid).interview["turns"])

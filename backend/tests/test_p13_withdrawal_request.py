"""Phase P13.3: "Withdraw from the study" records a request (participant ID + date only) for the research team and
deletes nothing; "Delete this working copy" keeps its behaviour (the study copy stays). Synthetic data only."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from fastapi.testclient import TestClient

from recruitbot.api.app import create_app
from recruitbot.config import load_config
from recruitbot.study_export import latest_export


@pytest.fixture
def cfg(tmp_path):
    return load_config(overrides={"privacy": {"sessions_dir": str(tmp_path / "sessions")},
                                  "study": {"eval_dir": str(tmp_path / "eval"), "analysis_lock_date": "2027-03-31"}})


def test_withdrawal_request_records_id_and_date_and_deletes_nothing(cfg):
    requests = cfg.path(cfg.study.eval_dir) / "withdrawal_requests.csv"
    with TestClient(create_app(cfg)) as c:
        sid = c.post("/api/sessions", json={"participant_id": "P07", "study": "interview"}).json()["session_id"]
        assert c.post(f"/api/sessions/{sid}/sus", json={"responses": [3] * 10}).status_code == 200  # export exists
        export_dir = cfg.path(cfg.study.eval_dir) / "interview_study" / "sessions" / sid
        before = {p.name: p.read_bytes() for p in export_dir.iterdir()}
        r = c.post(f"/api/sessions/{sid}/withdrawal-request")
        today = datetime.now(UTC).date().isoformat()
        assert r.status_code == 200 and r.json() == {"recorded": True, "participant_id": "P07", "date": today,
                                                      "analysis_lock_date": "2027-03-31"}
        assert requests.read_text(encoding="utf-8") == f"participant_id,date\nP07,{today}\n"  # ID and date only
        # nothing was deleted: the live session, its export and the export log are untouched
        assert c.get(f"/api/sessions/{sid}/report").status_code == 200
        assert {p.name: p.read_bytes() for p in export_dir.iterdir()} == before
        assert latest_export(cfg, sid)["verified"] == "true"
        # a repeated request is recorded again (the team sees every request)
        c.post(f"/api/sessions/{sid}/withdrawal-request")
        assert requests.read_text(encoding="utf-8").count("P07") == 2


def test_withdrawal_request_needs_a_study_session(cfg):
    with TestClient(create_app(cfg)) as c:
        plain = c.post("/api/sessions", json={}).json()["session_id"]
        r = c.post(f"/api/sessions/{plain}/withdrawal-request")
        assert r.status_code == 409 and "not a study session" in r.json()["detail"]
        assert c.post("/api/sessions/" + "0" * 32 + "/withdrawal-request").status_code == 404
    assert not (cfg.path(cfg.study.eval_dir) / "withdrawal_requests.csv").exists()


def test_delete_working_copy_keeps_the_study_copy(cfg):
    with TestClient(create_app(cfg)) as c:
        sid = c.post("/api/sessions", json={"participant_id": "P08", "study": "resume"}).json()["session_id"]
        c.post(f"/api/sessions/{sid}/sus", json={"responses": [3] * 10})
        assert c.delete(f"/api/sessions/{sid}").json() == {"deleted": True}
        assert c.get(f"/api/sessions/{sid}/report").status_code == 404
    assert (cfg.path(cfg.study.eval_dir) / "resume_study" / "sessions" / sid / "session.json").is_file()
    assert not (cfg.path(cfg.study.eval_dir) / "withdrawal_requests.csv").exists()


def test_config_exposes_the_lock_date(cfg):
    with TestClient(create_app(cfg)) as c:
        assert c.get("/api/config").json()["study"]["analysis_lock_date"] == "2027-03-31"

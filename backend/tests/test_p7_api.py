"""Phase P7: API, session store, retention, delete, offline network-block test, no resume text in logs."""

from __future__ import annotations

import json
import logging
import socket
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from recruitbot.api.app import create_app
from recruitbot.api.services import Services
from recruitbot.config import load_config
from recruitbot.llm.client import LLMClient
from recruitbot.session_store import SessionNotFoundError, SessionStore
from recruitbot.study import sus_score
from synthetic_helpers import SyntheticRoutingProvider


@pytest.fixture
def api_cfg(tmp_path):
    return load_config(overrides={"privacy": {"sessions_dir": str(tmp_path / "sessions")}})


@pytest.fixture
def client(api_cfg):
    with TestClient(create_app(api_cfg)) as c:
        yield c


def _new(client, **body):
    r = client.post("/api/sessions", json=body)
    assert r.status_code == 201, r.text
    return r.json()["session_id"]


# ---------------------------------------------------------------- meta endpoints


def test_health_reports_components(client):
    data = client.get("/api/health").json()
    assert data["app"] == "ok"
    assert {"reachable"} <= set(data["ollama"])
    assert data["spacy_model"]["name"] == "en_core_web_trf" and data["spacy_model"]["installed"] is True
    assert data["embedding_model"]["name"] == "sentence-transformers/all-mpnet-base-v2"


def test_config_is_effective_and_secret_free(client, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    data = client.get("/api/config").json()
    assert data["cloud_available"] is False and data["matcher"]["lambda"] == 0.1
    assert data["privacy"]["allow_cloud_default"] is False
    assert "sk-" not in json.dumps(data) and "source_path" not in data


def test_consent_text_not_approved(client):
    data = client.get("/api/study/consent").json()
    assert data["approved"] is False and "NOT APPROVED" in data["text"]


def test_cors_only_frontend_origin(client):
    ok = client.options("/api/config", headers={"Origin": "http://localhost:5173",
                                                "Access-Control-Request-Method": "GET"})
    assert ok.headers.get("access-control-allow-origin") == "http://localhost:5173"
    bad = client.options("/api/config", headers={"Origin": "https://evil.example",
                                                 "Access-Control-Request-Method": "GET"})
    assert "access-control-allow-origin" not in bad.headers


# ---------------------------------------------------------------- sessions, errors


def test_create_session_defaults_local(client, api_cfg):
    sid = _new(client, participant_id="P01", condition="control", session_index=2)
    rec = SessionStore(api_cfg.path(api_cfg.privacy.sessions_dir)).load(sid)
    assert rec.allow_cloud is False and rec.provider == "ollama" and rec.condition == "control"
    files = {p.name for p in (api_cfg.path(api_cfg.privacy.sessions_dir) / sid).iterdir()}
    assert files == {"session.json", "timings.json"}


def test_cloud_requires_key(client, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    r = client.post("/api/sessions", json={"allow_cloud": True})
    assert r.status_code == 400 and "OPENAI_API_KEY" in r.json()["detail"]


def test_body_validation(client):
    assert client.post("/api/sessions", json={"condition": "other"}).status_code == 422
    assert client.post("/api/sessions", json={"session_index": 9}).status_code == 422
    assert client.post("/api/sessions", json={"unexpected": 1}).status_code == 422


def test_unknown_session_404(client):
    for path in ["/api/sessions/" + "0" * 32 + "/report", "/api/sessions/not-a-session/report",
                 "/api/sessions/" + "a" * 32 + "/timings"]:
        r = client.get(path)
        assert r.status_code == 404 and r.json()["detail"] == "session not found"
    assert client.delete("/api/sessions/" + "b" * 32).status_code == 404


def test_upload_type_and_size_limits(tmp_path):
    cfg = load_config(overrides={"privacy": {"sessions_dir": str(tmp_path / "s")}, "api": {"max_upload_bytes": 10}})
    with TestClient(create_app(cfg)) as c:
        sid = _new(c)
        r = c.post(f"/api/sessions/{sid}/resume", files={"file": ("cv.txt", b"hello", "text/plain")})
        assert r.status_code == 415
        r = c.post(f"/api/sessions/{sid}/resume", files={"file": ("cv.pdf", b"%PDF-" + b"x" * 20, "application/pdf")})
        assert r.status_code == 413
        r = c.post(f"/api/sessions/{sid}/resume", files={"file": ("cv.pdf", b"", "application/pdf")})
        assert r.status_code == 422


def test_steps_must_happen_in_order(client):
    sid = _new(client)
    assert client.post(f"/api/sessions/{sid}/analyze").status_code == 409
    assert client.post(f"/api/sessions/{sid}/interview/start").status_code == 409
    r = client.post(f"/api/sessions/{sid}/interview/answer", json={"question_id": "q1", "answer": "x"})
    assert r.status_code == 409 and "start the interview" in r.json()["detail"]


def test_sus_endpoint_and_formula(client):
    assert sus_score([3] * 10) == 50.0
    assert sus_score([5, 1] * 5) == 100.0 and sus_score([1, 5] * 5) == 0.0
    sid = _new(client)
    assert client.post(f"/api/sessions/{sid}/sus", json={"responses": [3] * 10}).json() == {"sus_score": 50.0}
    assert client.post(f"/api/sessions/{sid}/sus", json={"responses": [6] * 10}).status_code == 422
    assert client.post(f"/api/sessions/{sid}/sus", json={"responses": [3] * 9}).status_code == 422
    assert client.get(f"/api/sessions/{sid}/report").json()["sus"]["score"] == 50.0
    with pytest.raises(ValueError):
        sus_score([3] * 9)


def test_delete_removes_everything(client, api_cfg):
    sid = _new(client)
    d = api_cfg.path(api_cfg.privacy.sessions_dir) / sid
    assert d.exists()
    assert client.delete(f"/api/sessions/{sid}").json() == {"deleted": True}
    assert not d.exists() and client.get(f"/api/sessions/{sid}/report").status_code == 404


def test_retention_sweep(tmp_path):
    store = SessionStore(tmp_path)
    old, new = store.create(), store.create()
    old.created_at = (datetime.now(UTC) - timedelta(days=31)).isoformat()
    store.save(old)
    assert store.sweep_expired(30) == [old.session_id]
    assert store.list_ids() == [new.session_id]
    with pytest.raises(SessionNotFoundError):
        store.load(old.session_id)


def test_retention_runs_on_server_start(tmp_path):
    cfg = load_config(overrides={"privacy": {"sessions_dir": str(tmp_path / "s")}})
    store = SessionStore(cfg.path(cfg.privacy.sessions_dir))
    rec = store.create()
    rec.created_at = (datetime.now(UTC) - timedelta(days=45)).isoformat()
    store.save(rec)
    with TestClient(create_app(cfg)):
        pass
    assert store.list_ids() == []


def test_timings_recorded(tmp_path):
    store = SessionStore(tmp_path)
    rec = store.create()
    store.append_timing(rec.session_id, "stage1_parse", 12.5)
    assert store.timings(rec.session_id)[0]["stage"] == "stage1_parse"


# ---------------------------------------------------------------- full flow with a synthetic LLM (test-only)


def _advice_reply(prompt: str) -> str:
    ids = [ln.split(" | ")[0][2:] for ln in prompt.splitlines() if ln.startswith("- ") and " | " in ln]
    return json.dumps({"failures": [{"criterion_id": i, "advice": f"Improve {i} in this resume."} for i in ids]})


def _synthetic_routes():
    n = {"q": 0}

    texts = ["How would you partition a Kafka topic for ordered processing of payment events?",
             "A stakeholder wants a dashboard tomorrow but the source data is broken; what do you do?",
             "Which SQL indexing strategy would you choose for a large reporting table, and why?",
             "Your manager asks you to skip code review to hit a deadline; how do you respond?"]

    def question(prompt):
        n["q"] += 1
        return json.dumps({"question": texts[(n["q"] - 1) % len(texts)]})

    return SyntheticRoutingProvider([
        ("Interviewer:", "Could you give one concrete example from your resume?"),
        ("rule-based checker", _advice_reply),
        ("technical interview question", question),
        ("behavioral (STAR)", json.dumps({"action": "built a data pipeline"})),
        ("situational interview", question),
        ("STAR method", json.dumps({"situation": "", "task": "", "action": "", "result": ""})),
        ("ideal model answer", lambda p: json.dumps(
            {"situation": "Sales fell 20%.", "task": "I owned 3 accounts.", "action": "I made 12 calls.",
             "result": "Revenue rose 15%."} if '"situation"' in p.split("Output ONLY")[-1] else
            {"reference_answer": "I cut latency 30%, served 2,000 users and saved $40k."})),
        ("interview coach giving brief", "Your answer is clear. Add the result next time."),
    ])


class SyntheticLLMServices(Services):
    """Test-only: real models, scripted LLM."""

    def client(self, rec):
        from recruitbot.llm.call_log import CallLogger

        return LLMClient(_synthetic_routes(), self.registry, CallLogger(self.store.calls_path(rec.session_id)),
                         self.cfg.llm.json_retry_attempts, context={"session_id": rec.session_id})


JD_TEXT = """Data Engineer
- Build batch data pipelines in Python and SQL on AWS.
- You must have experience with Kafka streaming.
- Mentor junior engineers and review code.
We offer health insurance."""


def _run_session(c, fixtures_dir, answers, condition=None):
    sid = _new(c, **({"condition": condition} if condition else {}))
    pdf = (fixtures_dir / "synthetic_resume_01.pdf").read_bytes()
    r = c.post(f"/api/sessions/{sid}/resume", files={"file": ("synthetic_resume_01.pdf", pdf, "application/pdf")})
    assert r.status_code == 200, r.text
    parsed = r.json()
    r = c.post(f"/api/sessions/{sid}/jd", json={"jd_text": JD_TEXT, "job_title": "Data Engineer"})
    assert r.status_code == 200 and r.json()["K"] >= 3
    r = c.post(f"/api/sessions/{sid}/analyze")
    assert r.status_code == 200, r.text
    analysis = r.json()
    r = c.post(f"/api/sessions/{sid}/interview/start")
    assert r.status_code == 200, r.text
    start = r.json()
    q = start["question"]
    responses = []
    i = 0
    while q is not None:
        r = c.post(f"/api/sessions/{sid}/interview/answer", json={"question_id": q["id"],
                                                                   "answer": answers[min(i, len(answers) - 1)]})
        assert r.status_code == 200, r.text
        body = r.json()
        responses.append(body)
        q = body["next_question"]
        i += 1
    return sid, parsed, analysis, start, responses


SMALL = {"interview": {"main_questions_per_session": 2,
                       "pool_sizes": {"technical_max": 1, "behavioral_max": 1, "behavioral_min": 1, "situational": 1}}}


@pytest.mark.models
def test_full_flow_with_synthetic_llm(tmp_path, fixtures_dir):
    cfg = load_config(overrides={"privacy": {"sessions_dir": str(tmp_path / "s")}, **SMALL})
    store = SessionStore(cfg.path(cfg.privacy.sessions_dir))
    with TestClient(create_app(cfg, SyntheticLLMServices(cfg, store))) as c:
        sid, parsed, analysis, start, responses = _run_session(
            c, fixtures_dir, ["I built Kafka streaming pipelines with Python and SQL on AWS for 2 million records."])
        assert parsed["file_type"] == "pdf" and analysis["ats"]["llm_explanations_valid"]
        assert len(analysis["ats"]["criteria"]) == 18 and 0 <= analysis["match"]["M"] <= 1
        assert "M_weighted" not in analysis["match"]
        assert start["pool_sizes"] == {"technical": 1, "behavioral": 1, "situational": 1}
        assert responses[-1]["terminated"] and responses[-1]["termination_reason"] == "max_main_questions"
        assert all(r["feedback"] is not None and not r["feedback_hidden"] for r in responses)
        # duplicate start and answering after the end are conflicts
        assert c.post(f"/api/sessions/{sid}/interview/start").status_code == 409
        r = c.post(f"/api/sessions/{sid}/interview/answer", json={"question_id": "q1", "answer": "x"})
        assert r.status_code == 409
        assert c.post(f"/api/sessions/{sid}/interview/end").json()["terminated"] is True
        report = c.get(f"/api/sessions/{sid}/report").json()
        assert len(report["feedback"]) == len(responses) and report["ats"]["A"] == analysis["ats"]["A"]
        stages = {t["stage"] for t in c.get(f"/api/sessions/{sid}/timings").json()}
        assert {"stage1_parse", "stage2_jd_clauses", "stage2_match", "stage3_ats", "stage4_pools", "stage4_turn",
                "stage5_feedback"} <= stages
        files = {p.name for p in (store.base / sid).iterdir()}
        assert files == {"session.json", "llm_calls.jsonl", "timings.json"}  # no original upload stored
        assert "%PDF" not in (store.base / sid / "session.json").read_text(encoding="utf-8")

        # control condition: same pipeline, follow-ups disabled, feedback hidden (but stored)
        sid2, *_, responses2 = _run_session(c, fixtures_dir, ["BAD answer about nothing."], condition="control")
        assert all(r["feedback"] is None and r["feedback_hidden"] for r in responses2)
        assert all(not r["turn"]["followup_triggered"] for r in responses2)
        assert len(c.get(f"/api/sessions/{sid2}/report").json()["feedback"]) == len(responses2)


# ---------------------------------------------------------------- offline (network-blocked) real session


LOCAL_HOSTS = {"127.0.0.1", "::1", "localhost"}


@pytest.mark.ollama
@pytest.mark.models
def test_full_session_offline_with_ollama_and_no_text_in_logs(tmp_path, fixtures_dir, monkeypatch, caplog, capfd):
    """Runs a complete session with provider=ollama while every non-localhost connection and DNS lookup is
    blocked (spec 14), and checks that no resume or answer text reaches the logs or stdout/stderr."""
    attempts: list[str] = []
    real_connect = socket.socket.connect
    real_getaddrinfo = socket.getaddrinfo

    def guarded_connect(self, address):
        host = address[0] if isinstance(address, tuple) else str(address)
        if host not in LOCAL_HOSTS:
            attempts.append(host)
            raise OSError(f"network blocked by test: {host}")
        return real_connect(self, address)

    def guarded_getaddrinfo(host, *args, **kwargs):
        if host not in LOCAL_HOSTS:
            attempts.append(str(host))
            raise socket.gaierror(f"DNS blocked by test: {host}")
        return real_getaddrinfo(host, *args, **kwargs)

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setattr(socket, "getaddrinfo", guarded_getaddrinfo)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    caplog.set_level(logging.DEBUG)

    cfg = load_config(overrides={"privacy": {"sessions_dir": str(tmp_path / "s")}, **SMALL})
    sensitive_answer = "Zebracorn pipeline at Infosys handled 2 million records per day with Kafka."
    with TestClient(create_app(cfg)) as c:
        sid, parsed, analysis, start, responses = _run_session(c, fixtures_dir, [sensitive_answer])
        assert c.get("/api/health").json()["ollama"]["reachable"]
        report = c.get(f"/api/sessions/{sid}/report").json()

    assert attempts == [], f"non-local network access attempted: {attempts}"
    assert report["provider"] == "ollama" and responses[-1]["terminated"]
    calls = [json.loads(line) for line in (tmp_path / "s" / sid / "llm_calls.jsonl").read_text(
        encoding="utf-8").splitlines()]
    assert calls and {e["provider"] for e in calls} == {"ollama"}

    out, err = capfd.readouterr()
    logged = caplog.text + out + err
    for fragment in ["Developed Python microservices", "synthetic.candidate01@example.com", "98765 43210",
                     "Zebracorn", "Synthetic Candidate One", "Build batch data pipelines"]:
        assert fragment not in logged, f"sensitive text leaked to logs: {fragment!r}"
    assert sid in caplog.text  # IDs and timings are logged

"""Phase P12.2: background questionnaire, screening, participant flow."""

from __future__ import annotations

import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from eval import participant_flow as PF
from eval import study_tools as T
from eval.common import DataMissingError
from recruitbot.api.app import create_app
from recruitbot.config import load_config
from recruitbot.study import SCREENING_CRITERIA, background_options, evaluate_screening

ALL_YES = {c["id"]: c["kind"] == "inclusion" for c in SCREENING_CRITERIA}


@pytest.fixture
def env(tmp_path):
    cfg = load_config(overrides={"privacy": {"sessions_dir": str(tmp_path / "s")},
                                 "study": {"screening_log": str(tmp_path / "eval" / "screening_log.csv"),
                                           "flow_file": str(tmp_path / "eval" / "flow.csv"),
                                           "eval_dir": str(tmp_path / "eval")}})
    with TestClient(create_app(cfg)) as c:
        yield c, cfg, tmp_path


# ---------------------------------------------------------------- screening


def test_criteria_match_the_ethics_application():
    ids = [c["id"] for c in SCREENING_CRITERIA]
    assert ids == ["IN1", "IN2", "IN3", "IN4", "IN5", "IN6", "EX1", "EX2", "EX3", "EX4"]
    assert [c["studies"] for c in SCREENING_CRITERIA if c["id"] == "IN6"] == [["interview"]]


def test_evaluate_screening():
    assert evaluate_screening("interview", ALL_YES) == (True, [])
    assert evaluate_screening("interview", {**ALL_YES, "IN1": False, "EX2": True}) == (False, ["IN1", "EX2"])
    resume_answers = {k: v for k, v in ALL_YES.items() if k != "IN6"}
    assert evaluate_screening("resume", resume_answers) == (True, [])
    with pytest.raises(ValueError, match="IN6"):
        evaluate_screening("interview", resume_answers)


def test_screening_endpoint_stores_only_anonymous_ineligible_results(env):
    c, cfg, tmp = env
    ok = c.post("/api/study/screening", json={"study": "interview", "answers": ALL_YES}).json()
    assert ok == {"eligible": True, "failed_criteria": []}
    log = tmp / "eval" / "screening_log.csv"
    assert not log.exists()  # nothing stored here for eligible people
    bad = c.post("/api/study/screening", json={"study": "resume", "answers": {**ALL_YES, "EX3": True}}).json()
    assert bad == {"eligible": False, "failed_criteria": ["EX3"]}
    rows = pd.read_csv(log)
    assert list(rows.columns) == ["date", "study", "eligible", "failed_criteria"]  # no participant data
    assert rows.iloc[0]["failed_criteria"] == "EX3"
    assert c.post("/api/study/screening", json={"study": "interview", "answers": {"IN1": True}}).status_code == 422


def test_ineligible_people_cannot_enrol_and_eligible_result_is_stored(env):
    c, cfg, tmp = env
    r = c.post("/api/sessions", json={"participant_id": "P1", "study": "interview",
                                      "screening": {"eligible": False, "failed_criteria": ["IN1"]}})
    assert r.status_code == 403
    r = c.post("/api/sessions", json={"participant_id": "P1", "study": "interview", "condition": "treatment",
                                      "consents": {"background": True, "fairness_audit": False},
                                      "screening": {"eligible": True, "failed_criteria": []}})
    sid = r.json()["session_id"]
    rec = json.loads((tmp / "s" / sid / "session.json").read_text(encoding="utf-8"))
    assert rec["consents"] == {"background": True, "fairness_audit": False}
    assert rec["screening"] == {"eligible": True, "failed_criteria": []} and rec["study"] == "interview"


# ---------------------------------------------------------------- background questionnaire


def test_background_requires_consent_and_valid_values(env):
    c, cfg, tmp = env
    no = c.post("/api/sessions", json={"participant_id": "P2", "study": "resume", "consents": {"background": False}}).json()["session_id"]
    assert c.post(f"/api/sessions/{no}/background", json={"age_band": "22-25"}).status_code == 403
    assert not (tmp / "s" / no / "background.json").exists()
    yes = c.post("/api/sessions", json={"participant_id": "P3", "study": "resume", "consents": {"background": True}}).json()["session_id"]
    for bad in ({"age_band": "17"}, {"english_proficiency": 6}, {"target_field": "law"},
                {"comment": "free text is not allowed"}, {"gender": "x"}):
        assert c.post(f"/api/sessions/{yes}/background", json=bad).status_code == 422, bad
    body = {"age_band": "22-25", "education_level": "prefer_not_to_say", "english_proficiency": 4}
    assert c.post(f"/api/sessions/{yes}/background", json=body).json() == {"saved": True}
    stored = json.loads((tmp / "s" / yes / "background.json").read_text(encoding="utf-8"))
    assert stored == {"participant_id": "P3", "answers": body}  # by participant ID only


def test_background_options_offer_prefer_not_to_say():
    opts = background_options()
    assert set(opts) == {"age_band", "education_level", "work_experience_years", "target_field", "english_proficiency"}
    assert all("prefer_not_to_say" in v for v in opts.values())
    assert opts["age_band"][:4] == ["18-21", "22-25", "26-30", "31+"]
    assert opts["english_proficiency"][:5] == [1, 2, 3, 4, 5]


def test_screening_criteria_endpoint(env):
    c, _, _ = env
    data = c.get("/api/study/screening-criteria").json()
    assert len(data["criteria"]) == 10 and data["background_fields"] == json.loads(json.dumps(background_options()))


# ---------------------------------------------------------------- participant flow


def _flow(tmp):
    f = tmp / "flow.csv"
    events = [("p1", "screened", "done", ""), ("p1", "eligible", "done", ""), ("p1", "consented", "done", ""),
              ("p1", "randomised", "done", ""), ("p1", "visit_1", "done", ""), ("p1", "visit_2", "dropped", "illness"),
              ("p2", "screened", "done", ""), ("p2", "eligible", "done", ""), ("p2", "consented", "done", ""),
              ("p2", "randomised", "done", ""), ("p2", "visit_1", "done", ""), ("p2", "visit_2", "done", ""),
              ("p2", "visit_3", "done", ""), ("p2", "visit_4", "done", ""), ("p2", "analysed", "done", ""),
              ("p3", "screened", "done", ""), ("p3", "eligible", "excluded", "pilot participant")]
    for pid, stage, status, reason in events:
        T.log_flow(f, f"synthetic_{pid}", "interview", stage, status, reason, "2026-01-01")
    return f


def test_log_flow_validates(tmp_path):
    f = tmp_path / "flow.csv"
    with pytest.raises(DataMissingError):
        T.log_flow(f, "p", "interview", "visit_9", "done")
    with pytest.raises(DataMissingError):
        T.log_flow(f, "p", "interview", "visit_1", "dropped")  # reason required
    with pytest.raises(DataMissingError):
        T.log_flow(f, "a,b", "interview", "visit_1", "done")
    T.log_flow(f, "p", "interview", "visit_1", "done", date="2026-02-03")
    assert f.read_text(encoding="utf-8").splitlines() == ["participant_id,study,stage,status,date,reason",
                                                          "p,interview,visit_1,done,2026-02-03,"]
    assert T.main(["log-flow", "--participant-id", "q", "--study", "interview", "--stage", "nope", "--status", "done",
                   "--flow", str(f)]) == 2


def test_participant_flow_outputs(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    _flow(data)
    pd.DataFrame({"participant_id": ["synthetic_p1", "synthetic_p2"], "condition": ["treatment", "control"]}).to_csv(
        data / "assignments.csv", index=False)
    pd.DataFrame({"date": ["2026-01-01"], "study": ["interview"], "eligible": [False], "failed_criteria": ["EX1"]}).to_csv(
        data / "screening_log.csv", index=False)
    out = PF.main(data, tmp_path / "results", "flow")
    counts = pd.read_csv(out / "counts_per_stage_and_arm.csv", skiprows=1)
    t = counts[(counts["arm"] == "treatment") & (counts["stage"] == "visit_2")].iloc[0]
    assert (t["done"], t["dropped"]) == (0, 1)
    c = counts[(counts["arm"] == "control") & (counts["stage"] == "analysed")].iloc[0]
    assert c["done"] == 1
    reasons = pd.read_csv(out / "dropout_reasons.csv", skiprows=1)
    assert set(reasons["reason"]) == {"illness", "pilot participant"}
    assert json.loads((out / "ineligible_screenings.json").read_text()) == {"interview": 1}
    assert (out / "consort_interview.pdf").is_file() and (out / "consort_interview.png").is_file()


def test_participant_flow_fails_loudly(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(DataMissingError):
        PF.main(tmp_path / "empty", tmp_path / "results")
    bad = tmp_path / "bad"
    bad.mkdir()
    pd.DataFrame([{"participant_id": "p", "study": "interview", "stage": "visit_7", "status": "done", "date": "d",
                   "reason": ""}]).to_csv(bad / "flow.csv", index=False)
    with pytest.raises(DataMissingError, match="visit_7"):
        PF.main(bad, tmp_path / "results")

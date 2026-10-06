"""Addendum 12.6: ``study_tools withdraw`` deletes a participant's data everywhere, replaces the flow rows with one
'withdrawn' row, writes an ID+date receipt and refuses after the analysis lock date. Synthetic data only."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from eval import study_tools
from eval.participant_flow import FLOW_COLUMNS, validate_flow
from eval.withdrawal import RECEIPTS, WITHDRAWN_REASON, WithdrawalRefusedError, withdraw
from recruitbot.config import load_config

SID = {"P07": ["a" * 32, "b" * 32], "P08": ["c" * 32]}
FILE_IDS = {"P07": ["R0000aaa1", "R0000aaa2"], "P08": ["R0000ccc1", "R0000ccc2"]}


def _w(path: Path, text: str | bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(text, bytes):
        path.write_bytes(text)
    else:
        path.write_text(text, encoding="utf-8", newline="\n")
    return path


def _session(pid: str, sid: str) -> str:
    return json.dumps({"session_id": sid, "participant_id": pid, "study": "interview",
                       "interview": {"turns": [{"answer_id": "a1"}, {"answer_id": "a2"}]}})


@pytest.fixture
def tree(tmp_path):
    """data/sessions + data/eval for two synthetic participants (P07 withdraws, P08 stays)."""
    sessions, ev = tmp_path / "sessions", tmp_path / "eval"
    for pid, sids in SID.items():
        for sid in sids:
            _w(sessions / sid / "session.json", _session(pid, sid))
            _w(sessions / sid / "llm_calls.jsonl", "{}\n")
            _w(ev / "interview_study" / "sessions" / sid / "session.json", _session(pid, sid))
    _w(sessions / ("d" * 32) / "session.json", json.dumps({"session_id": "d" * 32, "participant_id": None}))
    ratings = "rater_id,answer_id,structure,relevance,specificity,confidence,overall\n" + "".join(
        f"H1,{sid}:a{k},5,5,5,5,5\n" for sids in SID.values() for sid in sids for k in (1, 2))
    _w(ev / "interview_study" / "human_ratings.csv", ratings)
    rs = ev / "resume_study"
    _w(rs / "participants.csv", "participant_id,condition,domain,pre_file,post_file,jd_file\n"
                                "P07,treatment,data,p07_pre.pdf,p07_post.pdf,jd_p07.txt\n"
                                "P08,control,data,p08_pre.pdf,p08_post.pdf,jd_shared.txt\n"
                                "P09,control,data,p09_pre.pdf,p09_post.pdf,jd_shared.txt\n")
    for name in ("p07_pre.pdf", "p07_post.pdf", "p08_pre.pdf", "p08_post.pdf"):
        _w(rs / "files" / name, b"%PDF-synthetic " + name.encode())
    _w(rs / "jds" / "jd_p07.txt", "JD only P07 used")
    _w(rs / "jds" / "jd_shared.txt", "JD used by P08 and P09")
    key = "file_id,participant_id,phase\n" + "".join(
        f"{f},{pid},{ph}\n" for pid, fs in FILE_IDS.items() for f, ph in zip(fs, ("pre", "post"), strict=True))
    _w(rs / "rating_key.csv", key)
    _w(rs / "recruiter_ratings.csv", "rater_id,file_id,rating_1_10\n" + "".join(
        f"R1,{f},7\n" for fs in FILE_IDS.values() for f in fs))
    pk = ev / "packets"
    _w(pk / "KEY_do_not_share" / "rating_key.csv", key)
    _w(pk / "KEY_do_not_share" / "packet_key_full.csv", "file_id,participant_id,phase,packet,held_back\n" + "".join(
        f"{f},{pid},pre,packet_01,{f.endswith('2')}\n" for pid, fs in FILE_IDS.items() for f in fs))
    _w(pk / "KEY_do_not_share" / "redaction_report.csv", "file_id,token,line,context,match\n"
                                                        "R0000aaa2,asha,3,\"Asha's project\",exact\n"
                                                        "R0000ccc2,ravi,4,\"Ravi's tool\",exact\n")
    _w(pk / "KEY_do_not_share" / "reviews.csv", "file_id,reviewer,reviewed_on\nR0000ccc2,PS,2026-09-01\n")
    for fs in FILE_IDS.values():
        _w(pk / "packets_for_raters" / "packet_01" / f"{fs[0]}.pdf", b"%PDF-packet")
        _w(pk / "held_back_pending_review" / f"{fs[1]}.pdf", b"%PDF-held")
    _w(pk / "answers_for_raters.csv", "answer_id,question,answer\n" + "".join(
        f"{sid}:a1,\"Q?\",\"multi\nline answer\"\n" for sids in SID.values() for sid in sids))
    _w(ev / "sus" / "responses.csv", "participant_id,condition," + ",".join(f"item_{i}" for i in range(1, 11)) + "\n"
       + "P07,treatment," + ",".join(["3"] * 10) + "\nP08,control," + ",".join(["4"] * 10) + "\n")
    _w(ev / "assignments.csv", "participant_id,condition\nP07,treatment\nP08,control\n")
    _w(ev / "export_log.csv", "exported_at,session_id,participant_id\n2026-09-01,"
                              f"{SID['P07'][0]},P07\n2026-09-01,{SID['P08'][0]},P08\n")
    _w(ev / "fairness" / "consent.csv", "res_id,fairness_consent,participant_id\nr01,yes,P07\nr02,yes,P08\n")
    _w(ev / "fairness" / "resumes" / "r01.pdf", b"%PDF-fair-r01")
    _w(ev / "fairness" / "resumes" / "r02.pdf", b"%PDF-fair-r02")
    _w(ev / "matching" / "resumes" / "r01.pdf", b"%PDF-matching-r01-not-a-participant")  # same stem, other study
    _w(ev / "matching" / "judgments.csv", "rater_id,jd_id,res_id,grade\nM1,j1,r01,2\n")
    _w(ev / "withdrawal_requests.csv", "participant_id,date\nP07,2026-10-01\nP08,2026-10-02\n")  # P13.3
    _w(ev / "screening_log.csv", "date,study,eligible,failed_criteria\n2026-09-01,interview,false,EX1\n")
    _w(ev / "flow.csv", ",".join(FLOW_COLUMNS) + "\n"
       + "".join(f"P07,interview,{s},done,2026-09-0{i + 1},\n"
                 for i, s in enumerate(["screened", "eligible", "consented", "randomised", "visit_1"]))
       + "P08,interview,screened,done,2026-09-01,\nP08,interview,visit_1,dropped,2026-09-05,moved away\n")
    return {"sessions": sessions, "eval": ev, "flow": ev / "flow.csv"}


def _snapshot(root: Path) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def _run(tree, **kw):
    return withdraw("P07", tree["sessions"], tree["eval"], tree["flow"], kw.pop("lock", None), **kw)


def test_withdraw_deletes_everything_of_the_participant_only(tree, tmp_path):
    before = _snapshot(tmp_path)
    report = _run(tree, today=date(2026, 10, 6))
    after = _snapshot(tmp_path)
    ev = tree["eval"]
    # sessions: live and exported, all of P07's, none of the others
    for sid in SID["P07"]:
        assert not (tree["sessions"] / sid).exists() and not (ev / "interview_study" / "sessions" / sid).exists()
    assert (tree["sessions"] / SID["P08"][0]).is_dir() and (tree["sessions"] / ("d" * 32)).is_dir()
    assert (ev / "interview_study" / "sessions" / SID["P08"][0]).is_dir()
    # no file left anywhere mentions P07, its sessions, answers or packet files
    gone = ["P07", *SID["P07"], *FILE_IDS["P07"], "p07_", "jd_p07", "asha"]
    for rel, data in after.items():
        if rel.endswith(RECEIPTS) or rel == "eval/flow.csv":  # receipt and withdrawn flow row keep the ID
            continue
        text = data.decode("utf-8", errors="ignore")
        for token in gone:
            assert token not in text and token not in rel, (rel, token)
    assert "eval/fairness/resumes/r01.pdf" not in after and "eval/fairness/resumes/r02.pdf" in after
    # local IDs (res_id) are followed only inside the folder of the CSV that linked them
    assert after["eval/matching/resumes/r01.pdf"] == before["eval/matching/resumes/r01.pdf"]
    assert after["eval/matching/judgments.csv"] == before["eval/matching/judgments.csv"]
    assert (ev / "resume_study" / "jds" / "jd_shared.txt").is_file()  # still used by P08/P09
    # everything not linked to P07 is byte-identical
    for rel, data in before.items():
        untouched = not any(t in rel or t in data.decode("utf-8", errors="ignore") for t in gone + ["r01"])
        if untouched and rel != "eval/flow.csv":
            assert after[rel] == data, rel
    # rows of other participants are kept
    assert list(pd.read_csv(ev / "resume_study" / "participants.csv")["participant_id"]) == ["P08", "P09"]
    assert list(pd.read_csv(ev / "resume_study" / "recruiter_ratings.csv")["file_id"]) == FILE_IDS["P08"]
    assert list(pd.read_csv(ev / "packets" / "KEY_do_not_share" / "redaction_report.csv")["file_id"]) == ["R0000ccc2"]
    answers = pd.read_csv(ev / "packets" / "answers_for_raters.csv")
    assert list(answers["answer_id"]) == [f"{SID['P08'][0]}:a1"] and answers["answer"][0] == "multi\nline answer"
    assert len(pd.read_csv(ev / "interview_study" / "human_ratings.csv")) == 2
    # the processed request is removed (the receipt replaces it); other requests stay
    assert list(pd.read_csv(ev / "withdrawal_requests.csv")["participant_id"]) == ["P08"]
    # flow: P07's rows replaced by one 'withdrawn' row at the last stage reached; P08 unchanged
    flow = validate_flow(pd.read_csv(ev / "flow.csv"), "flow.csv")
    mine = flow[flow["participant_id"] == "P07"]
    assert len(mine) == 1 and mine.iloc[0].to_dict() == {
        "participant_id": "P07", "study": "interview", "stage": "visit_1", "status": "withdrawn",
        "date": "2026-10-06", "reason": WITHDRAWN_REASON}
    assert len(flow[flow["participant_id"] == "P08"]) == 2
    # receipt: ID and date only
    assert (ev / RECEIPTS).read_text(encoding="utf-8") == "participant_id,date\nP07,2026-10-06\n"
    assert report.flow_rows_replaced == 5 and len(report.session_dirs) == 4
    assert "withdrawal of P07: deleted 4 session folder(s)" in report.summary()


def test_dry_run_changes_nothing(tree, tmp_path):
    before = _snapshot(tmp_path)
    report = _run(tree, dry_run=True)
    assert _snapshot(tmp_path) == before
    assert report.receipt is None and len(report.session_dirs) == 4
    names = {p.name for p in report.files}
    assert {"p07_pre.pdf", "p07_post.pdf", "jd_p07.txt", "r01.pdf", "R0000aaa1.pdf", "R0000aaa2.pdf"} == names
    assert "would delete" in report.summary()


def test_withdraw_respects_lock_date(tree, tmp_path):
    before = _snapshot(tmp_path)
    with pytest.raises(WithdrawalRefusedError, match="analysis lock date \\(2026-10-01") as exc:
        _run(tree, lock=date(2026, 10, 1), today=date(2026, 10, 2))
    assert "Nothing was deleted" in exc.value.message
    assert _snapshot(tmp_path) == before
    _run(tree, lock=date(2026, 10, 1), today=date(2026, 10, 1))  # on the lock date itself it still works
    assert not (tree["sessions"] / SID["P07"][0]).exists()


def test_withdraw_second_time_and_unknown_participant(tree):
    _run(tree, today=date(2026, 10, 6))
    report = _run(tree, today=date(2026, 10, 7))  # repeat: nothing left, flow row already withdrawn-only
    assert report.session_dirs == [] and report.files == [] and report.csv_rows == {}
    flow = pd.read_csv(tree["flow"])
    assert list(flow.loc[flow["participant_id"] == "P07", "date"]) == ["2026-10-07"]
    assert (tree["eval"] / RECEIPTS).read_text(encoding="utf-8").count("P07") == 2
    with pytest.raises(SystemExit):
        withdraw(" ", tree["sessions"], tree["eval"], tree["flow"], None)


def test_cli_withdraw_and_lock(tree, monkeypatch, capsys):
    def cfg(lock):
        return load_config(overrides={"privacy": {"sessions_dir": str(tree["sessions"])},
                                      "study": {"eval_dir": str(tree["eval"]), "flow_file": str(tree["flow"]),
                                                "analysis_lock_date": lock}})

    monkeypatch.setattr(study_tools, "load_config", lambda: cfg("2000-01-01"))
    assert study_tools.main(["withdraw", "--participant-id", "P07"]) == 3
    assert "REFUSED" in capsys.readouterr().err and (tree["sessions"] / SID["P07"][0]).exists()
    monkeypatch.setattr(study_tools, "load_config", lambda: cfg(None))
    assert study_tools.main(["withdraw", "--participant-id", "P07", "--dry-run"]) == 0
    assert "would delete 4 session folder(s)" in capsys.readouterr().out
    assert study_tools.main(["withdraw", "--participant-id", "P07"]) == 0
    assert not (tree["sessions"] / SID["P07"][0]).exists()


def test_cli_export_session(tmp_path, monkeypatch, capsys):
    from recruitbot.session_store import SessionStore

    cfg = load_config(overrides={"privacy": {"sessions_dir": str(tmp_path / "s")},
                                 "study": {"eval_dir": str(tmp_path / "eval")}})
    store = SessionStore(cfg.path(cfg.privacy.sessions_dir))
    rec = store.create(participant_id="P20", study="interview")
    plain = store.create()
    monkeypatch.setattr(study_tools, "load_config", lambda: cfg)
    assert study_tools.main(["export-session", "--session-id", rec.session_id]) == 0
    assert "verified=true" in capsys.readouterr().out
    assert (tmp_path / "eval" / "interview_study" / "sessions" / rec.session_id / "session.json").is_file()
    assert study_tools.main(["export-session", "--session-id", plain.session_id]) == 2
    assert "not a study session" in capsys.readouterr().err
    assert study_tools.main(["export-session", "--session-id", "0" * 32]) == 2

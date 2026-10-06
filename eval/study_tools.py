"""Study tools (spec 15.1, 15.3, 15.4).

Subcommands:
  assign                 random assignment with a fixed seed (global_seed) to treatment / control, balanced
  make-rating-packets    redact (addendum 12.4), render to new PDFs, shuffle into blinded packets; files with remaining
                         name tokens are held back; key + redaction report go to KEY_do_not_share/
  mark-reviewed          release a held-back packet file after manual review of its redaction report
  make-answer-packets    blinded, redacted interview answers (no condition, session or participant) + key
  export-for-annotation  parser-extracted text of resumes for Label Studio / doccano, plus ner_gold/texts/
  import-annotations     Label Studio JSON or doccano JSONL export -> ner_gold/{annotator}/{doc_id}.jsonl
  log-flow               append one participant-flow event to data/eval/flow.csv (addendum 12.2)
  export-session         copy a study session to data/eval with contact details stripped, verified by SHA-256 and
                         logged in data/eval/export_log.csv (addendum 12.6; the API runs the same export automatically)
  withdraw               delete a participant's data everywhere and write a receipt (addendum 12.6)

Outputs go to the folder given with --out (export-session and withdraw work on data/sessions/ and data/eval/);
nothing is written to results/.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import uuid
from pathlib import Path

import pandas as pd

from recruitbot.config import load_config

from .common import DataMissingError, read_csv, require_dir, require_file
from .ner_eval import LABELS


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


def _csv(path: Path, df: pd.DataFrame) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, lineterminator="\n")
    return path


# ---------------------------------------------------------------------------------------------- assign


def assign(participants_csv: Path, out: Path, seed: int) -> Path:
    """Balanced random assignment: shuffle with the fixed seed, then alternate treatment/control."""
    df = read_csv(participants_csv, "participant list", ["participant_id"])
    ids = sorted(df["participant_id"].astype(str).unique())
    if len(ids) != len(df):
        raise DataMissingError("participant_id values must be unique")
    rng = random.Random(seed)
    rng.shuffle(ids)
    rows = [{"participant_id": pid, "condition": "treatment" if i % 2 == 0 else "control"} for i, pid in enumerate(ids)]
    _write(out / "ASSIGNMENT_README.txt", f"Assigned with random.Random(seed={seed}); balanced alternation after "
                                         "shuffling. Give each participant only their own condition.\n")
    return _csv(out / "assignments.csv", pd.DataFrame(rows).sort_values("participant_id"))


# ---------------------------------------------------------------------------------------------- rating packets

HELD_BACK = "held_back_pending_review"
KEY_DIR = "KEY_do_not_share"


def make_rating_packets(study_dir: Path, out: Path, seed: int, n_packets: int = 1) -> Path:
    """Redacted, shuffled, blinded packets (addendum 12.4). Every resume (PDF or DOCX) is parsed, redacted and
    rendered to a new plain PDF. Files whose redaction report lists remaining name tokens are held back in
    ``held_back_pending_review/`` until ``mark-reviewed``. The key and the redaction report go to
    ``KEY_do_not_share/``."""
    from recruitbot.stage1_parser.parser import ResumeParser

    from .redaction import redact_resume, render_pdf

    require_dir(study_dir, "resume study folder")
    parts = read_csv(study_dir / "participants.csv", "participants", ["participant_id", "pre_file", "post_file"])
    files = []
    for _, p in parts.iterrows():
        for phase in ("pre", "post"):
            src = study_dir / "files" / str(p[f"{phase}_file"])
            if not src.is_file():
                raise DataMissingError(f"{src} not found")
            files.append((str(p["participant_id"]), phase, src))
    rng = random.Random(seed)
    rng.shuffle(files)
    parser = ResumeParser(load_config())
    key_rows, report_rows = [], []
    packets = out / "packets_for_raters"
    held = out / HELD_BACK
    for i, (pid, phase, src) in enumerate(files):
        file_id = f"R{uuid.UUID(int=rng.getrandbits(128)).hex[:8]}"
        packet = f"packet_{i % n_packets + 1:02d}"
        parsed = parser.parse(src.read_bytes(), src.name)
        red = redact_resume(parsed)
        pdf = render_pdf(red.text, parsed)
        flagged = bool(red.remaining_name_tokens)
        dest = (held if flagged else packets / packet) / f"{file_id}.pdf"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(pdf)
        key_rows.append({"file_id": file_id, "participant_id": pid, "phase": phase, "packet": packet,
                         "held_back": flagged, **{f"redacted_{k}": v for k, v in red.counts.items()}})
        report_rows += [{"file_id": file_id, **row} for row in red.remaining_name_tokens]
    packets.mkdir(parents=True, exist_ok=True)
    _write(packets / "RATING_INSTRUCTIONS.txt", "Rate each resume from 1 (poor) to 10 (excellent) for the target "
                                                "role. Record rater_id, file_id, rating_1_10 in recruiter_ratings.csv.\n")
    _csv(packets / "recruiter_ratings_TEMPLATE.csv",
         pd.DataFrame({"rater_id": "", "file_id": sorted(k["file_id"] for k in key_rows), "rating_1_10": ""}))
    _csv(out / KEY_DIR / "redaction_report.csv",
         pd.DataFrame(report_rows, columns=["file_id", "token", "line", "context", "match"]))
    full_key = pd.DataFrame(key_rows)
    _csv(out / KEY_DIR / "packet_key_full.csv", full_key)
    return _csv(out / KEY_DIR / "rating_key.csv", full_key[["file_id", "participant_id", "phase"]])


def mark_reviewed(out: Path, file_id: str, reviewer: str) -> Path:
    """Release a held-back packet file after a human reviewed its remaining name occurrences (addendum 12.4)."""
    from datetime import date as _date

    src = out / HELD_BACK / f"{file_id}.pdf"
    require_file(src, f"held-back packet {file_id}")
    if not reviewer.strip():
        raise DataMissingError("mark-reviewed: --reviewer is required")
    key = read_csv(out / KEY_DIR / "packet_key_full.csv", "packet key", ["file_id", "packet"])
    row = key.loc[key["file_id"] == file_id]
    if row.empty:
        raise DataMissingError(f"{file_id} is not in the packet key")
    dest = out / "packets_for_raters" / str(row["packet"].iloc[0]) / f"{file_id}.pdf"
    dest.parent.mkdir(parents=True, exist_ok=True)
    src.replace(dest)
    log = out / KEY_DIR / "reviews.csv"
    pd.DataFrame([{"file_id": file_id, "reviewer": reviewer.strip(), "reviewed_on": _date.today().isoformat()}]).to_csv(
        log, mode="a", header=not log.exists(), index=False, lineterminator="\n")
    return dest


# ---------------------------------------------------------------------------------------------- answer packets


def make_answer_packets(sessions_dir: Path, out: Path, seed: int) -> Path:
    """Blinded answers for human raters. E-mails, phone numbers, URLs and the participant's own name (the PERSON
    entities of their parsed resume's contact section) are redacted; company and college names stay."""
    from .redaction import redact_answer

    require_dir(sessions_dir, "interview session folders")
    rows, key = [], []
    for d in sorted(p for p in sessions_dir.iterdir() if p.is_dir()):
        f = d / "session.json"
        if not f.is_file():
            continue
        rec = json.loads(f.read_text(encoding="utf-8"))
        names = [e["text"] for e in ((rec.get("resume") or {}).get("entities") or [])
                 if e.get("label") == "PERSON" and e.get("section") == "contact"]
        for t in (rec.get("interview") or {}).get("turns", []):
            aid = f"{rec['session_id']}:{t['answer_id']}"
            rows.append({"answer_id": aid, "question": t["question"]["text"], "answer": redact_answer(t["answer"], names)})
            key.append({"answer_id": aid, "participant_id": rec.get("participant_id"), "condition": rec.get("condition"),
                        "session_index": rec.get("session_index"), "pool": t["question"]["pool"]})
    if not rows:
        raise DataMissingError(f"no interview answers found in {sessions_dir}")
    random.Random(seed).shuffle(rows)
    template = pd.DataFrame(rows).assign(rater_id="", structure="", relevance="", specificity="", confidence="",
                                         overall="")
    _csv(out / "answers_for_raters.csv", template)
    return _csv(out / KEY_DIR / "answer_key.csv", pd.DataFrame(key))


# ---------------------------------------------------------------------------------------------- annotation


def export_for_annotation(resumes_dir: Path, out: Path) -> Path:
    from recruitbot.stage1_parser.parser import ResumeParser

    require_dir(resumes_dir, "resumes to export")
    cfg = load_config()
    parser = ResumeParser(cfg)
    files = sorted(p for p in resumes_dir.iterdir() if p.suffix.lower() in (".pdf", ".docx"))
    if not files:
        raise DataMissingError(f"no .pdf/.docx resumes in {resumes_dir}")
    ls_tasks, doccano = [], []
    for p in files:
        parsed = parser.parse(p.read_bytes(), p.name)
        doc_id = p.stem
        _write(out / "ner_gold" / "texts" / f"{doc_id}.txt", parsed.text)
        ls_tasks.append({"id": doc_id, "data": {"doc_id": doc_id, "text": parsed.text}})
        doccano.append({"doc_id": doc_id, "text": parsed.text})
    _write(out / "label_studio_tasks.json", json.dumps(ls_tasks, indent=1))
    _write(out / "doccano.jsonl", "".join(json.dumps(r) + "\n" for r in doccano))
    labels_xml = "".join(f'<Label value="{lbl}"/>' for lbl in LABELS)
    _write(out / "label_studio_config.xml",
           f'<View><Labels name="label" toName="text">{labels_xml}</Labels><Text name="text" value="$text"/></View>\n')
    return out


def _check_span(text: str, start: int, end: int, label: str, where: str) -> dict:
    if label not in LABELS:
        raise DataMissingError(f"{where}: label {label!r} not in {LABELS}")
    if not (0 <= start < end <= len(text)):
        raise DataMissingError(f"{where}: span {start}-{end} outside the text")
    return {"start": start, "end": end, "label": label}


def import_annotations(export: Path, annotator: str, texts_dir: Path, out: Path) -> Path:
    """Label Studio JSON export (list of tasks with annotations[].result[].value{start,end,labels}) or doccano
    JSONL ({doc_id, text, label: [[start, end, label]]})."""
    require_file(export, "annotation export")
    require_dir(texts_dir, "exported texts (ner_gold/texts)")
    raw = export.read_text(encoding="utf-8")
    docs: dict[str, list[dict]] = {}
    if export.suffix.lower() == ".json":
        for task in json.loads(raw):
            doc_id = task["data"]["doc_id"]
            text = (texts_dir / f"{doc_id}.txt").read_text(encoding="utf-8")
            spans = []
            for ann in task.get("annotations", [])[:1]:
                for r in ann.get("result", []):
                    v = r["value"]
                    spans.append(_check_span(text, int(v["start"]), int(v["end"]), v["labels"][0], doc_id))
            docs[doc_id] = spans
    else:
        for n, line in enumerate(raw.splitlines(), start=1):
            if not line.strip():
                continue
            obj = json.loads(line)
            doc_id = obj["doc_id"]
            text = (texts_dir / f"{doc_id}.txt").read_text(encoding="utf-8")
            docs[doc_id] = [_check_span(text, int(s), int(e), lbl, f"line {n}") for s, e, lbl in obj.get("label", [])]
    if not docs:
        raise DataMissingError(f"no annotated documents in {export}")
    for doc_id, spans in docs.items():
        _write(out / annotator / f"{doc_id}.jsonl", "".join(json.dumps(s) + "\n" for s in spans))
    return out / annotator


# ---------------------------------------------------------------------------------------------- participant flow


def log_flow(flow_path: Path, participant_id: str, study: str, stage: str, status: str, reason: str = "",
             date: str | None = None) -> Path:
    from datetime import date as _date

    from .participant_flow import FLOW_COLUMNS, STAGES, STATUSES, STUDIES

    for name, value, allowed in (("study", study, STUDIES), ("stage", stage, STAGES), ("status", status, STATUSES)):
        if value not in allowed:
            raise DataMissingError(f"log-flow: {name} {value!r} not in {allowed}")
    if not participant_id.strip() or "," in participant_id:
        raise DataMissingError("log-flow: participant_id must be non-empty and contain no commas")
    if status != "done" and not reason.strip():
        raise DataMissingError(f"log-flow: a reason is required for status {status!r}")
    row = pd.DataFrame([{"participant_id": participant_id.strip(), "study": study, "stage": stage, "status": status,
                         "date": date or _date.today().isoformat(), "reason": reason.strip()}])[FLOW_COLUMNS]
    flow_path.parent.mkdir(parents=True, exist_ok=True)
    row.to_csv(flow_path, mode="a", header=not flow_path.exists(), index=False, lineterminator="\n")
    return flow_path


# ---------------------------------------------------------------------------------------------- export / withdraw


def export_session_cli(cfg, session_id: str):
    """Addendum 12.6: the same export the API runs at session end and SUS submission."""
    from recruitbot.session_store import SessionNotFoundError, SessionStore
    from recruitbot.study_export import StudyExportError, export_session

    store = SessionStore(cfg.path(cfg.privacy.sessions_dir))
    try:
        return export_session(cfg, store, session_id, "manual")
    except SessionNotFoundError as exc:
        raise DataMissingError(f"export-session: session {session_id} not found in {store.base}") from exc
    except StudyExportError as exc:
        raise DataMissingError(f"export-session: {exc}") from exc


def _data_command(cfg, args) -> int:
    from .withdrawal import WithdrawalRefusedError, withdraw

    try:
        if args.cmd == "export-session":
            r = export_session_cli(cfg, args.session_id)
            print(f"done: {r.path} (sha256 {r.sha256}, verified={str(r.verified).lower()}, "
                  f"{r.redacted_strings} contact string(s) stripped)")
        else:
            report = withdraw(args.participant_id, cfg.path(cfg.privacy.sessions_dir), cfg.path(cfg.study.eval_dir),
                              cfg.path(cfg.study.flow_file), cfg.study.analysis_lock_date, dry_run=args.dry_run)
            print(report.summary())
            if args.dry_run:
                for p in report.session_dirs + report.files:
                    print(f"  {p}")
                for p, n in report.csv_rows.items():
                    print(f"  {p}: {n} row(s)")
    except DataMissingError as exc:
        print(exc.code, file=sys.stderr)
        return 2
    except WithdrawalRefusedError as exc:
        print(exc.code, file=sys.stderr)
        return 3
    return 0


# ---------------------------------------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> int:
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("assign")
    a.add_argument("--participants", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("make-rating-packets")
    r.add_argument("--study-dir", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--packets", type=int, default=1)
    q = sub.add_parser("make-answer-packets")
    q.add_argument("--sessions-dir", type=Path, required=True)
    q.add_argument("--out", type=Path, required=True)
    e = sub.add_parser("export-for-annotation")
    e.add_argument("--resumes", type=Path, required=True)
    e.add_argument("--out", type=Path, required=True)
    i = sub.add_parser("import-annotations")
    i.add_argument("--export", type=Path, required=True)
    i.add_argument("--annotator", required=True)
    i.add_argument("--texts", type=Path, required=True)
    i.add_argument("--out", type=Path, required=True)
    mr = sub.add_parser("mark-reviewed")
    mr.add_argument("--out", type=Path, required=True, help="the folder given to make-rating-packets --out")
    mr.add_argument("--file-id", required=True)
    mr.add_argument("--reviewer", required=True)
    f = sub.add_parser("log-flow")
    f.add_argument("--participant-id", required=True)
    f.add_argument("--study", required=True, choices=["interview", "resume"])
    f.add_argument("--stage", required=True)
    f.add_argument("--status", required=True)
    f.add_argument("--reason", default="")
    f.add_argument("--date", default=None)
    f.add_argument("--flow", type=Path, default=cfg.path(cfg.study.flow_file))
    x = sub.add_parser("export-session")
    x.add_argument("--session-id", required=True)
    w = sub.add_parser("withdraw")
    w.add_argument("--participant-id", required=True)
    w.add_argument("--dry-run", action="store_true", help="list what would be deleted, change nothing")
    args = ap.parse_args(argv)
    if args.cmd in ("export-session", "withdraw"):
        return _data_command(cfg, args)
    seed = cfg.reproducibility.global_seed
    try:
        if args.cmd == "assign":
            result = assign(args.participants, args.out, seed)
        elif args.cmd == "make-rating-packets":
            result = make_rating_packets(args.study_dir, args.out, seed, args.packets)
        elif args.cmd == "make-answer-packets":
            result = make_answer_packets(args.sessions_dir, args.out, seed)
        elif args.cmd == "export-for-annotation":
            result = export_for_annotation(args.resumes, args.out)
        elif args.cmd == "mark-reviewed":
            result = mark_reviewed(args.out, args.file_id, args.reviewer)
        elif args.cmd == "import-annotations":
            result = import_annotations(args.export, args.annotator, args.texts, args.out)
        else:
            result = log_flow(args.flow, args.participant_id, args.study, args.stage, args.status, args.reason,
                              args.date)
    except DataMissingError as exc:
        print(exc.code, file=sys.stderr)
        return 2
    print(f"done: {result}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Participant withdrawal (addendum 12.6): ``python -m eval.study_tools withdraw --participant-id X``.

Deletes everything linked to the participant:

* session folders whose ``session.json`` carries the ID — live ones in ``data/sessions/`` and exported copies in any
  ``data/eval/**/sessions/`` folder (all studies);
* every CSV row under ``data/eval/`` with that ``participant_id`` (participants, assignments, rating keys, packet
  keys, answer keys, SUS responses, export log, ...), and, through the IDs those rows and sessions link to, every row
  with the participant's ``session_id``, ``answer_id`` or packet ``file_id`` (ratings, redaction reports, reviews,
  answer packets); ``res_id`` / ``doc_id`` links are followed only inside the folder of the CSV that linked them;
* the files those IDs name: rating-packet PDFs (``{file_id}.pdf``, held back or not), the participant's resumes
  (``pre_file`` / ``post_file`` in ``files/``), a target JD in ``jds/`` once no remaining participant uses it, and
  files named by a linked ``res_id`` / ``doc_id``;
* the participant's rows in ``flow.csv``, replaced by one row per study with ``status: withdrawn`` (stage = the last
  stage reached, so the CONSORT diagram still counts the withdrawal; no other data).

It appends a receipt (participant ID and date only) to ``withdrawals.csv``. After ``study.analysis_lock_date`` it
refuses and explains why. Nothing outside ``data/sessions/`` and ``data/eval/`` is touched.
"""

from __future__ import annotations

import csv
import io
import json
import shutil
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from .common import DataMissingError

GLOBAL_ID_COLUMNS = ("session_id", "answer_id", "file_id")  # random IDs, unique across all of data/eval
LOCAL_ID_COLUMNS = ("res_id", "doc_id")  # meaningful only inside the folder of the CSV that links them
RESUME_FILE_COLUMNS = ("pre_file", "post_file")
WITHDRAWN_REASON = "withdrew consent; data deleted"
RECEIPTS = "withdrawals.csv"


class WithdrawalRefusedError(SystemExit):
    """Exit code 3: withdrawal is no longer possible (after the analysis lock date)."""

    def __init__(self, message: str):
        super().__init__(f"REFUSED: {message}")
        self.message = message


@dataclass
class WithdrawalReport:
    participant_id: str
    dry_run: bool
    session_dirs: list[Path] = field(default_factory=list)
    files: list[Path] = field(default_factory=list)
    csv_rows: dict[Path, int] = field(default_factory=dict)
    flow_rows_replaced: int = 0
    receipt: Path | None = None

    def summary(self) -> str:
        verb = "would delete" if self.dry_run else "deleted"
        return (f"withdrawal of {self.participant_id}: {verb} {len(self.session_dirs)} session folder(s), "
                f"{len(self.files)} file(s), {sum(self.csv_rows.values())} CSV row(s) in {len(self.csv_rows)} "
                f"file(s); {self.flow_rows_replaced} flow row(s) replaced by 'withdrawn'"
                + (f"; receipt in {self.receipt}" if self.receipt else ""))


# ---------------------------------------------------------------------------------------------- csv io


def _read(path: Path) -> tuple[str, list[str], list[list[str]]]:
    """(leading '#' provenance line or '', header, rows)."""
    text = path.read_text(encoding="utf-8")
    first = ""
    if text.startswith("#"):
        first, _, text = text.partition("\n")
        first += "\n"
    rows = list(csv.reader(io.StringIO(text)))
    if not rows:
        return first, [], []
    return first, rows[0], rows[1:]


def _write(path: Path, first: str, header: list[str], rows: list[list[str]]) -> None:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(first + buf.getvalue(), encoding="utf-8", newline="")
    tmp.replace(path)


def _scope(csv_path: Path) -> Path:
    """Folder whose files a CSV's local IDs refer to (the packet output folder for KEY_do_not_share/ keys)."""
    parent = csv_path.parent
    return parent.parent if parent.name == "KEY_do_not_share" else parent


# ---------------------------------------------------------------------------------------------- withdraw


def withdraw(participant_id: str, sessions_dir: Path, eval_dir: Path, flow_path: Path, lock_date: date | None,
             today: date | None = None, dry_run: bool = False) -> WithdrawalReport:
    pid = participant_id.strip()
    if not pid or "," in pid:
        raise DataMissingError("withdraw: participant_id must be non-empty and contain no commas")
    today = today or date.today()
    if lock_date is not None and today > lock_date:
        raise WithdrawalRefusedError(
            f"the analysis lock date ({lock_date.isoformat()}, config study.analysis_lock_date) has passed "
            f"(today is {today.isoformat()}). After that date the data set is frozen for the pre-registered "
            "analysis, as stated in the consent information, so the participant's data can no longer be removed. "
            "Nothing was deleted.")
    eval_dir, sessions_dir = Path(eval_dir), Path(sessions_dir)
    report = WithdrawalReport(pid, dry_run)

    # 1. session folders (live and exported) and the IDs they link to
    session_ids: set[str] = set()
    answer_ids: set[str] = set()
    candidates = list(sessions_dir.glob("*/session.json")) if sessions_dir.is_dir() else []
    if eval_dir.is_dir():
        candidates += [p for p in eval_dir.rglob("session.json") if p.parent.parent.name == "sessions"]
    for path in sorted(candidates):
        try:
            rec = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise DataMissingError(f"withdraw: cannot read {path} ({exc}); fix or remove it, then run again") from exc
        if str(rec.get("participant_id") or "") != pid:
            continue
        report.session_dirs.append(path.parent)
        sid = str(rec.get("session_id") or path.parent.name)
        session_ids.add(sid)
        for t in (rec.get("interview") or {}).get("turns", []):
            answer_ids.add(f"{sid}:{t['answer_id']}")

    # 2. CSV rows, iterated until no new linked IDs appear
    flow_path = Path(flow_path)
    skip = {flow_path.resolve(), (eval_dir / RECEIPTS).resolve()}
    tables = {}
    if eval_dir.is_dir():
        for path in sorted(eval_dir.rglob("*.csv")):
            if path.resolve() not in skip:
                tables[path] = _read(path)
    global_ids = {"session_id": set(session_ids), "answer_id": set(answer_ids), "file_id": set()}
    local_ids: dict[Path, dict[str, set[str]]] = {}
    resume_files: set[Path] = set()
    jd_candidates: set[Path] = set()
    removed: dict[Path, set[int]] = {p: set() for p in tables}
    changed = True
    while changed:
        changed = False
        for path, (_, header, rows) in tables.items():
            col = {name: i for i, name in enumerate(header)}
            scope = _scope(path)
            for n, row in enumerate(rows):
                if n in removed[path] or len(row) != len(header):
                    continue
                hit = "participant_id" in col and row[col["participant_id"]].strip() == pid
                hit = hit or any(c in col and row[col[c]] in global_ids[c] for c in GLOBAL_ID_COLUMNS)
                for s, ids in local_ids.items():
                    if path.is_relative_to(s):
                        hit = hit or any(c in col and row[col[c]] in ids.get(c, set()) for c in LOCAL_ID_COLUMNS)
                if not hit:
                    continue
                removed[path].add(n)
                changed = True
                for c in GLOBAL_ID_COLUMNS:
                    if c in col and row[col[c]]:
                        global_ids[c].add(row[col[c]])
                for c in LOCAL_ID_COLUMNS:
                    if c in col and row[col[c]]:
                        local_ids.setdefault(scope, {}).setdefault(c, set()).add(row[col[c]])
                for c in RESUME_FILE_COLUMNS:
                    if c in col and row[col[c]]:
                        resume_files.add(scope / "files" / row[col[c]])
                if "jd_file" in col and row[col["jd_file"]]:
                    jd_candidates.add(scope / "jds" / row[col["jd_file"]])
    report.csv_rows = {p: len(r) for p, r in removed.items() if r}

    # 3. files named by the linked IDs (a JD only when no remaining row still uses it)
    still_used_jds = set()
    for path, (_, header, rows) in tables.items():
        if "jd_file" in header:
            i = header.index("jd_file")
            still_used_jds |= {_scope(path) / "jds" / r[i] for n, r in enumerate(rows)
                               if n not in removed[path] and len(r) == len(header)}
    files = {p for p in resume_files | (jd_candidates - still_used_jds) if p.is_file()}
    in_session = {d.resolve() for d in report.session_dirs}
    if eval_dir.is_dir():
        for p in eval_dir.rglob("*"):
            if not p.is_file() or any(q in in_session for q in p.resolve().parents):
                continue
            if p.stem in global_ids["file_id"]:
                files.add(p)
            for s, ids in local_ids.items():
                if p.is_relative_to(s) and any(p.stem in ids.get(c, set()) for c in LOCAL_ID_COLUMNS):
                    files.add(p)
    report.files = sorted(files)

    # 4. flow rows
    flow = _read(flow_path) if flow_path.is_file() else None
    flow_keep, flow_new = [], []
    if flow is not None:
        from .participant_flow import STAGES

        first, header, rows = flow
        col = {name: i for i, name in enumerate(header)}
        mine = [r for r in rows if len(r) == len(header) and r[col["participant_id"]].strip() == pid]
        flow_keep = [r for r in rows if r not in mine]
        for study in dict.fromkeys(r[col["study"]] for r in mine):
            stages = [r[col["stage"]] for r in mine if r[col["study"]] == study and r[col["stage"]] in STAGES]
            last = max(stages, key=STAGES.index) if stages else STAGES[0]
            new = {"participant_id": pid, "study": study, "stage": last, "status": "withdrawn",
                   "date": today.isoformat(), "reason": WITHDRAWN_REASON}
            flow_new.append([new.get(h, "") for h in header])
        report.flow_rows_replaced = len(mine)

    if dry_run:
        return report

    # 5. apply
    for d in report.session_dirs:
        shutil.rmtree(d)
    for p in report.files:
        p.unlink()
    for path, rows_removed in removed.items():
        if rows_removed:
            first, header, rows = tables[path]
            _write(path, first, header, [r for n, r in enumerate(rows) if n not in rows_removed])
    if flow is not None and report.flow_rows_replaced:
        _write(flow_path, flow[0], flow[1], flow_keep + flow_new)
    receipts = eval_dir / RECEIPTS
    receipts.parent.mkdir(parents=True, exist_ok=True)
    new_file = not receipts.exists()
    with receipts.open("a", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        if new_file:
            w.writerow(["participant_id", "date"])
        w.writerow([pid, today.isoformat()])
    report.receipt = receipts
    return report

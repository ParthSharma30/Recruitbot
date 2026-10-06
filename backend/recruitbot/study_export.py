"""Study-data export before automatic deletion (addendum 12.6).

A study session (``participant_id`` set) is copied to ``{study.eval_dir}/interview_study/sessions/{session_id}/`` or
``{study.eval_dir}/resume_study/sessions/{session_id}/`` when the session ends and again when the SUS questionnaire
is submitted. The copy keeps the session files unchanged except that the participant's stored contact details
(e-mail, phone, links) are removed: ``resume.contact`` is emptied and every exact occurrence of those strings — in the
parse and wherever the resume text was quoted, e.g. the ATS-advice prompt in ``llm_calls.jsonl`` — becomes
``[REDACTED]``. The original upload (if kept at all) is never exported.

Every export is verified by SHA-256 (the written files are read back and compared) and recorded in
``{study.eval_dir}/export_log.csv``. Retention deletes a study session only if :func:`export_verified` holds: the
latest log row for it is verified, the exported files still hash to the logged value, and the live session files
have not changed since (so later changes are never lost).

Used by the API in-process and by ``python -m eval.study_tools export-session``.
"""

from __future__ import annotations

import contextlib
import csv
import hashlib
import json
import os
import shutil
import threading
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .config import AppConfig
from .session_store import SessionRecord, SessionStore
from .text_utils import EMAIL_RE, LINK_RE, find_phones

REDACTED = "[REDACTED]"
EXPORT_FILES = ("session.json", "llm_calls.jsonl", "timings.json", "background.json")
STUDY_DIRS = {"interview": "interview_study", "resume": "resume_study"}
LOG_COLUMNS = ["exported_at", "session_id", "participant_id", "study", "trigger", "n_files", "sha256",
               "source_sha256", "verified", "path"]
TRIGGERS = ("session_end", "sus", "manual")

_log_lock = threading.Lock()


class StudyExportError(RuntimeError):
    pass


@dataclass(frozen=True)
class ExportResult:
    session_id: str
    path: Path
    sha256: str
    source_sha256: str
    verified: bool
    redacted_strings: int


# ---------------------------------------------------------------------------------------------- paths


def eval_dir(cfg: AppConfig) -> Path:
    return cfg.path(cfg.study.eval_dir)


def export_log_path(cfg: AppConfig) -> Path:
    return eval_dir(cfg) / "export_log.csv"


def export_path(cfg: AppConfig, rec: SessionRecord) -> Path:
    if rec.study not in STUDY_DIRS:
        raise StudyExportError(f"session {rec.session_id}: study is {rec.study!r}; expected one of {list(STUDY_DIRS)}")
    return eval_dir(cfg) / STUDY_DIRS[rec.study] / "sessions" / rec.session_id


def is_study_session(rec: SessionRecord) -> bool:
    return bool(rec.participant_id)


# ---------------------------------------------------------------------------------------------- contact stripping


def contact_strings(resume: dict[str, Any] | None) -> list[str]:
    """The participant's stored contact details plus every raw occurrence the parser's own patterns find in the
    resume text (the stored phone is whitespace-normalised, the raw one may not be). Longest first."""
    if not resume:
        return []
    found: set[str] = set()
    contact = resume.get("contact") or {}
    for value in [contact.get("email"), contact.get("phone"), *(contact.get("links") or [])]:
        if value:
            found.add(value)
    text = resume.get("text") or "\n".join(resume.get("lines") or [])
    found |= {m.group(0) for m in EMAIL_RE.finditer(text)}
    found |= {m.group(0) for m in find_phones(text)}
    for m in LINK_RE.finditer(text):
        found |= {m.group(0), m.group(0).rstrip(".")}
    return sorted((s for s in found if s.strip()), key=lambda s: (-len(s), s))


def _scrub(obj: Any, strings: list[str]) -> Any:
    if isinstance(obj, str):
        for s in strings:
            obj = obj.replace(s, REDACTED)
        return obj
    if isinstance(obj, list):
        return [_scrub(v, strings) for v in obj]
    if isinstance(obj, dict):
        return {k: _scrub(v, strings) for k, v in obj.items()}
    return obj


def stripped_files(session_dir: Path) -> tuple[dict[str, bytes], int]:
    """The exported copy of each session file (name -> bytes) and the number of contact strings removed."""
    raw = json.loads((session_dir / "session.json").read_text(encoding="utf-8"))
    strings = contact_strings(raw.get("resume"))
    out: dict[str, bytes] = {}
    data = _scrub(raw, strings)
    if data.get("resume"):
        data["resume"]["contact"] = {"email": None, "phone": None, "links": []}
    out["session.json"] = SessionRecord.model_validate(data).model_dump_json(indent=1).encode("utf-8")
    calls = session_dir / "llm_calls.jsonl"
    if calls.is_file():
        lines = []
        for line in calls.read_text(encoding="utf-8").splitlines():
            if line and any(s in line for s in strings):
                line = json.dumps(_scrub(json.loads(line), strings), ensure_ascii=False)
            lines.append(line + "\n")
        out["llm_calls.jsonl"] = "".join(lines).encode("utf-8")
    for name in ("timings.json", "background.json"):
        if (session_dir / name).is_file():
            out[name] = (session_dir / name).read_bytes()
    return out, len(strings)


# ---------------------------------------------------------------------------------------------- hashing


def files_sha256(files: dict[str, bytes]) -> str:
    """One SHA-256 over the sorted (name, SHA-256 of content) pairs."""
    lines = "".join(f"{name}  {hashlib.sha256(files[name]).hexdigest()}\n" for name in sorted(files))
    return hashlib.sha256(lines.encode("utf-8")).hexdigest()


def dir_sha256(directory: Path, names: tuple[str, ...] = EXPORT_FILES) -> str:
    return files_sha256({n: (directory / n).read_bytes() for n in names if (directory / n).is_file()})


# ---------------------------------------------------------------------------------------------- export


def export_session(cfg: AppConfig, store: SessionStore, sid: str, trigger: str) -> ExportResult:
    """Export one study session, verify it by SHA-256 and append a row to export_log.csv. Raises
    StudyExportError for non-study sessions; a failed verification is logged with verified=false and raised."""
    if trigger not in TRIGGERS:
        raise StudyExportError(f"unknown export trigger {trigger!r}; allowed: {TRIGGERS}")
    rec = store.load(sid)
    if not is_study_session(rec):
        raise StudyExportError(f"session {sid} is not a study session (no participant_id); nothing exported")
    src = store.dir(sid)
    dest = export_path(cfg, rec)
    source_sha = dir_sha256(src)
    files, n_redacted = stripped_files(src)
    expected = files_sha256(files)
    tmp_root = eval_dir(cfg) / ".export_tmp"  # outside the sessions folders, so a crash never leaves a half copy
    tmp = tmp_root / uuid.uuid4().hex         # where the evaluation scripts would read it
    tmp.mkdir(parents=True)
    for name, data in files.items():
        (tmp / name).write_bytes(data)
    dest.parent.mkdir(parents=True, exist_ok=True)
    old = None
    if dest.exists():
        old = tmp_root / uuid.uuid4().hex
        os.replace(dest, old)
    os.replace(tmp, dest)
    if old is not None:
        shutil.rmtree(old)
    with contextlib.suppress(OSError):  # another export may be using it
        tmp_root.rmdir()
    actual = dir_sha256(dest)
    verified = actual == expected and set(files) == {p.name for p in dest.iterdir()}
    result = ExportResult(sid, dest, actual, source_sha, verified, n_redacted)
    _append_log(cfg, rec, trigger, len(files), result)
    if not verified:
        raise StudyExportError(f"export of session {sid} failed SHA-256 verification ({actual} != {expected})")
    return result


def _append_log(cfg: AppConfig, rec: SessionRecord, trigger: str, n_files: int, r: ExportResult) -> None:
    path = export_log_path(cfg)
    row = {"exported_at": datetime.now(UTC).isoformat(), "session_id": rec.session_id,
           "participant_id": rec.participant_id, "study": rec.study, "trigger": trigger, "n_files": n_files,
           "sha256": r.sha256, "source_sha256": r.source_sha256, "verified": str(r.verified).lower(),
           "path": r.path.relative_to(eval_dir(cfg)).as_posix()}
    with _log_lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        new = not path.exists()
        with path.open("a", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=LOG_COLUMNS, lineterminator="\n")
            if new:
                w.writeheader()
            w.writerow(row)


def latest_export(cfg: AppConfig, sid: str) -> dict[str, str] | None:
    path = export_log_path(cfg)
    if not path.is_file():
        return None
    with path.open(encoding="utf-8", newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r.get("session_id") == sid]
    return rows[-1] if rows else None


def export_verified(cfg: AppConfig, store: SessionStore, sid: str) -> tuple[bool, str]:
    """(True, "") only if the latest export of ``sid`` was verified, its files still hash to the logged value and
    the live session has not changed since. Otherwise (False, why)."""
    row = latest_export(cfg, sid)
    if row is None:
        return False, "never exported"
    if row["verified"] != "true":
        return False, "latest export failed verification"
    dest = eval_dir(cfg) / row["path"]
    if not dest.is_dir():
        return False, "exported copy is missing"
    if dir_sha256(dest) != row["sha256"]:
        return False, "exported copy no longer matches its SHA-256"
    if dir_sha256(store.dir(sid)) != row["source_sha256"]:
        return False, "session changed after the last export"
    return True, ""

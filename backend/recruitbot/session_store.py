"""Session store (spec 14): data/sessions/{session_id}/ with session.json, llm_calls.jsonl, timings.json.

Only extracted text is stored, never the original upload (unless privacy.store_original_uploads is true).
Sessions older than privacy.session_retention_days are deleted by ``sweep_expired`` (study sessions only after a
verified export, addendum 12.6).
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import threading
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field

from .schemas import ATSResult, FeedbackResult, JDClause, MatchResult, ParsedResume

if TYPE_CHECKING:
    from collections.abc import Callable

log = logging.getLogger("recruitbot.session_store")
_SID = re.compile(r"^[0-9a-f]{32}$")


class SessionNotFoundError(KeyError):
    pass


class SessionRecord(BaseModel):
    session_id: str
    created_at: str
    participant_id: str | None = None
    study: Literal["interview", "resume"] | None = None  # addendum 12.2/12.6: which study a study session belongs to
    condition: Literal["treatment", "control"] | None = None
    session_index: int | None = None
    consents: dict[str, bool] = Field(default_factory=dict)  # e.g. {"background": true, "fairness_audit": false}
    screening: dict[str, Any] | None = None  # {"eligible": true, "failed_criteria": []} (eligible participants only)
    allow_cloud: bool = False
    provider: str = "ollama"
    resume: ParsedResume | None = None
    resume_file_type: str | None = None
    jd_text: str | None = None
    job_title: str | None = None
    clauses: list[JDClause] | None = None
    match: MatchResult | None = None
    ats: ATSResult | None = None
    interview: dict[str, Any] | None = None  # serialized InterviewState
    feedback: list[FeedbackResult] = Field(default_factory=list)
    sus: dict[str, Any] | None = None
    ended_at: str | None = None


class SessionStore:
    def __init__(self, base_dir: Path):
        self.base = Path(base_dir)
        self.base.mkdir(parents=True, exist_ok=True)
        self._locks: dict[str, threading.RLock] = {}
        self._guard = threading.Lock()

    # ------------------------------------------------------------------ paths and locks

    def dir(self, sid: str) -> Path:
        if not _SID.match(sid):
            raise SessionNotFoundError(sid)
        return self.base / sid

    def lock(self, sid: str) -> threading.RLock:
        with self._guard:
            return self._locks.setdefault(sid, threading.RLock())

    def calls_path(self, sid: str) -> Path:
        return self.dir(sid) / "llm_calls.jsonl"

    def timings_path(self, sid: str) -> Path:
        return self.dir(sid) / "timings.json"

    # ------------------------------------------------------------------ CRUD

    def create(self, **fields: Any) -> SessionRecord:
        sid = uuid.uuid4().hex
        rec = SessionRecord(session_id=sid, created_at=datetime.now(UTC).isoformat(), **fields)
        self.dir(sid).mkdir(parents=True, exist_ok=False)
        self.save(rec)
        self._write_json(self.timings_path(sid), [])
        return rec

    def exists(self, sid: str) -> bool:
        try:
            return (self.dir(sid) / "session.json").is_file()
        except SessionNotFoundError:
            return False

    def load(self, sid: str) -> SessionRecord:
        path = self.dir(sid) / "session.json"
        if not path.is_file():
            raise SessionNotFoundError(sid)
        return SessionRecord.model_validate_json(path.read_text(encoding="utf-8"))

    def save(self, rec: SessionRecord) -> None:
        self._write_text(self.dir(rec.session_id) / "session.json", rec.model_dump_json(indent=1))

    def delete(self, sid: str) -> bool:
        d = self.dir(sid)
        if not d.exists():
            return False
        shutil.rmtree(d)
        with self._guard:
            self._locks.pop(sid, None)
        return True

    def list_ids(self) -> list[str]:
        return sorted(p.name for p in self.base.iterdir() if p.is_dir() and _SID.match(p.name))

    def save_background(self, sid: str, participant_id: str | None, answers: dict[str, Any]) -> Path:
        path = self.dir(sid) / "background.json"
        self._write_json(path, {"participant_id": participant_id, "answers": answers})
        return path

    def save_upload(self, sid: str, data: bytes, ext: str) -> Path:
        path = self.dir(sid) / f"original_upload{ext}"
        path.write_bytes(data)
        return path

    # ------------------------------------------------------------------ timings

    def append_timing(self, sid: str, stage: str, ms: float) -> None:
        with self.lock(sid):
            path = self.timings_path(sid)
            data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
            data.append({"stage": stage, "ms": round(ms, 3), "at": datetime.now(UTC).isoformat()})
            self._write_json(path, data)

    def timings(self, sid: str) -> list[dict[str, Any]]:
        path = self.timings_path(sid)
        if not path.exists():
            raise SessionNotFoundError(sid)
        return json.loads(path.read_text(encoding="utf-8"))

    # ------------------------------------------------------------------ retention

    def sweep_expired(self, days: int, now: datetime | None = None,
                      export_verified: Callable[[str], tuple[bool, str]] | None = None) -> list[str]:
        """Delete sessions older than ``days``. A study session (participant_id set) is deleted only if
        ``export_verified(sid)`` confirms a verified, up-to-date export (addendum 12.6); otherwise it is kept and a
        warning is logged. Without ``export_verified`` no study session is ever deleted. A session whose
        session.json exists but cannot be read is kept as well (it might be a study session)."""
        cutoff = (now or datetime.now(UTC)) - timedelta(days=days)
        removed = []
        for sid in self.list_ids():
            path = self.dir(sid) / "session.json"
            rec = None
            try:
                rec = self.load(sid)
                created = datetime.fromisoformat(rec.created_at)
            except SessionNotFoundError:
                created = datetime.fromtimestamp(self.dir(sid).stat().st_mtime, UTC)
            except ValueError:
                if path.is_file() and datetime.fromtimestamp(path.stat().st_mtime, UTC) < cutoff:
                    log.warning("retention: kept session=%s: session.json unreadable, cannot rule out study data", sid)
                continue
            if created >= cutoff:
                continue
            if rec is not None and rec.participant_id:
                ok, why = export_verified(sid) if export_verified else (False, "no export check available")
                if not ok:
                    log.warning("retention: kept study session=%s: no verified export (%s)", sid, why)
                    continue
            self.delete(sid)
            removed.append(sid)
        return removed

    # ------------------------------------------------------------------ io

    @staticmethod
    def _write_text(path: Path, text: str) -> None:
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(text, encoding="utf-8", newline="\n")
        os.replace(tmp, path)

    def _write_json(self, path: Path, obj: Any) -> None:
        self._write_text(path, json.dumps(obj, indent=1))

"""FastAPI application (spec 12). All responses use the Section 5 schemas; errors carry a `detail` message.

Logging: only session IDs, stage names and timings are logged — never resume, JD or answer text (spec 14).
"""

from __future__ import annotations

import asyncio
import contextlib
import csv
import logging
import threading
from datetime import UTC, datetime
from typing import Any, Literal

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from ..config import AppConfig, get_config
from ..llm.base import CloudNotPermittedError
from ..logging_policy import apply_log_policy
from ..schemas import ATSResult, FeedbackResult, MatchResult, ParsedResume, Question, Turn
from ..session_store import SessionNotFoundError, SessionRecord, SessionStore
from ..stage1_parser.extract import UnsupportedFileError
from ..stage1_parser.parser import ResumeParser
from ..stage2_matcher.matcher import match_resume
from ..stage2_matcher.units import MatchValidationError, jd_clauses
from ..stage3_ats.scorer import ATSScorer, ATSValidationError
from ..stage4_interview.engine import InterviewEngine, InterviewError, InterviewState, condition_is_adaptive
from ..stage4_interview.pools import PoolBuilder
from ..stage5_feedback.engine import FeedbackEngine
from ..study import SCREENING_CRITERIA, BackgroundAnswers, background_options, evaluate_screening, sus_score
from ..study_export import StudyExportError, export_session, export_verified
from ..timing import stage_timer
from .services import Services

log = logging.getLogger("recruitbot.api")

ALLOWED_EXTENSIONS = (".pdf", ".docx")


# ---------------------------------------------------------------------------------------------- bodies


class _Body(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ConsentsBody(_Body):
    background: bool = False
    fairness_audit: bool = False


class ScreeningResult(_Body):
    eligible: bool
    failed_criteria: list[str] = Field(default_factory=list)


class ScreeningBody(_Body):
    study: Literal["interview", "resume"]
    answers: dict[str, bool]


class CreateSessionBody(_Body):
    participant_id: str | None = Field(default=None, max_length=64)
    study: Literal["interview", "resume"] | None = None
    condition: Literal["treatment", "control"] | None = None
    session_index: int | None = Field(default=None, ge=1, le=4)
    allow_cloud: bool = False
    consents: ConsentsBody | None = None
    screening: ScreeningResult | None = None


class JDBody(_Body):
    jd_text: str = Field(min_length=1, max_length=50_000)
    job_title: str | None = Field(default=None, max_length=200)


class AnswerBody(_Body):
    question_id: str
    answer: str = Field(max_length=20_000)


class SUSBody(_Body):
    responses: list[int] = Field(min_length=10, max_length=10)


class AnalyzeResponse(BaseModel):
    match: MatchResult
    ats: ATSResult


class StartResponse(BaseModel):
    question: Question | None
    terminated: bool
    termination_reason: str | None
    pool_sizes: dict[str, int]
    pool_events: list[dict[str, Any]]


class AnswerResponse(BaseModel):
    turn: Turn
    feedback: FeedbackResult | None  # None in the control condition (feedback hidden during practice)
    feedback_hidden: bool
    next_question: Question | None
    terminated: bool
    termination_reason: str | None


# ---------------------------------------------------------------------------------------------- app


def create_app(cfg: AppConfig | None = None, services: Services | None = None) -> FastAPI:
    cfg = cfg or get_config()
    apply_log_policy()
    store = services.store if services else SessionStore(cfg.path(cfg.privacy.sessions_dir))
    svc = services or Services(cfg, store)
    withdrawal_lock = threading.Lock()

    def sweep() -> list[str]:  # study sessions are deleted only after a verified export (addendum 12.6)
        return store.sweep_expired(cfg.privacy.session_retention_days,
                                   export_verified=lambda sid: export_verified(cfg, store, sid))

    def export_study(rec: SessionRecord, trigger: str) -> dict[str, Any] | None:
        """Export a study session to data/eval (addendum 12.6). A failure never blocks the participant: it is
        logged (the session is then kept by retention, because no verified export exists) and reported."""
        if not rec.participant_id:
            return None
        try:
            r = export_session(cfg, store, rec.session_id, trigger)
        except (StudyExportError, OSError) as exc:
            log.error("study export failed session=%s trigger=%s: %s", rec.session_id, trigger, type(exc).__name__)
            return {"verified": False}
        log.info("study export session=%s trigger=%s verified=%s", rec.session_id, trigger, r.verified)
        return {"verified": r.verified, "sha256": r.sha256}

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI):
        removed = sweep()
        log.info("retention sweep on start removed=%d", len(removed))

        async def daily():
            while True:
                await asyncio.sleep(cfg.privacy.retention_sweep_interval_hours * 3600)
                n = len(sweep())
                log.info("retention sweep removed=%d", n)

        task = asyncio.create_task(daily())
        try:
            yield
        finally:
            task.cancel()

    app = FastAPI(title="RecruitBot API", version="1.1.0", lifespan=lifespan)
    app.state.services = svc
    app.add_middleware(CORSMiddleware, allow_origins=list(cfg.api.frontend_origins), allow_credentials=False,
                       allow_methods=["GET", "POST", "DELETE"], allow_headers=["Content-Type"])

    # ------------------------------------------------------------------ error mapping

    def _handler(status: int):
        async def handle(request: Request, exc: Exception) -> JSONResponse:
            detail = str(exc.args[0]) if exc.args else type(exc).__name__
            if isinstance(exc, SessionNotFoundError):
                detail = "session not found"
            return JSONResponse(status_code=status, content={"detail": detail})
        return handle

    app.add_exception_handler(SessionNotFoundError, _handler(404))
    app.add_exception_handler(InterviewError, _handler(409))
    app.add_exception_handler(MatchValidationError, _handler(422))
    app.add_exception_handler(ATSValidationError, _handler(422))
    app.add_exception_handler(UnsupportedFileError, _handler(415))
    app.add_exception_handler(CloudNotPermittedError, _handler(400))

    # ------------------------------------------------------------------ helpers

    def require(rec: SessionRecord, *fields: str) -> None:
        missing = [f for f in fields if getattr(rec, f) is None]
        if missing:
            steps = {"resume": "upload a resume", "jd_text": "submit a job description", "clauses":
                     "submit a job description", "match": "run /analyze", "interview": "start the interview"}
            raise HTTPException(409, detail="; ".join(sorted({steps[f] for f in missing})) + " first")

    # ------------------------------------------------------------------ meta endpoints

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        import spacy
        from huggingface_hub import try_to_load_from_cache

        emb_cached = isinstance(try_to_load_from_cache(cfg.matcher.embedding_model, "config.json"), str)
        loaded = svc.models_loaded()
        return {
            "app": "ok",
            "ollama": svc.ollama_health(),
            "spacy_model": {"name": cfg.parser.spacy_model, "installed": spacy.util.is_package(cfg.parser.spacy_model),
                            "loaded": loaded["spacy"]},
            "embedding_model": {"name": cfg.matcher.embedding_model, "cached": emb_cached,
                                "loaded": loaded["embedding"]},
        }

    @app.get("/api/config")
    def config() -> dict[str, Any]:
        data = cfg.model_dump(by_alias=True, exclude={"source_path"})
        data["cloud_available"] = svc.cloud_available()
        return data

    @app.get("/api/study/consent")
    def consent() -> dict[str, Any]:
        path = cfg.path(cfg.study.consent_text)
        return {"text": path.read_text(encoding="utf-8"), "approved": cfg.study.consent_approved}

    @app.get("/api/study/screening-criteria")
    def screening_criteria() -> dict[str, Any]:
        return {"criteria": SCREENING_CRITERIA, "background_fields": background_options()}

    @app.post("/api/study/screening")
    def screening(body: ScreeningBody) -> dict[str, Any]:
        """Evaluates the checklist. Only the result and the failed criterion IDs are kept, and only for ineligible
        people is anything written here (anonymously, for participant-flow counts); eligible results travel with
        the session that is created next."""
        try:
            eligible, failed = evaluate_screening(body.study, body.answers)
        except ValueError as exc:
            raise HTTPException(422, detail=str(exc)) from exc
        if not eligible:
            path = cfg.path(cfg.study.screening_log)
            path.parent.mkdir(parents=True, exist_ok=True)
            new = not path.exists()
            with open(path, "a", encoding="utf-8", newline="\n") as fh:
                if new:
                    fh.write("date,study,eligible,failed_criteria\n")
                fh.write(f"{datetime.now(UTC).date().isoformat()},{body.study},false,{';'.join(failed)}\n")
        return {"eligible": eligible, "failed_criteria": failed}

    # ------------------------------------------------------------------ sessions

    @app.post("/api/sessions", status_code=201)
    def create_session(body: CreateSessionBody) -> SessionRecord:
        if body.allow_cloud and not svc.cloud_available():
            raise HTTPException(400, detail="cloud model requested but OPENAI_API_KEY is not configured")
        if body.screening is not None and not body.screening.eligible:
            raise HTTPException(403, detail="not eligible: enrolment is blocked by the screening checklist")
        study = body.study or ("interview" if body.condition else None)
        if body.participant_id and study is None:
            raise HTTPException(422, detail="study ('interview' or 'resume') is required when participant_id is set")
        rec = store.create(participant_id=body.participant_id, study=study, condition=body.condition,
                           session_index=body.session_index, allow_cloud=body.allow_cloud,
                           provider="openai" if body.allow_cloud else "ollama",
                           consents=(body.consents or ConsentsBody()).model_dump(),
                           screening=body.screening.model_dump() if body.screening else None)
        log.info("session created session=%s", rec.session_id)
        return rec

    @app.post("/api/sessions/{sid}/resume")
    async def upload_resume(sid: str, file: UploadFile = File(...)) -> ParsedResume:
        store.load(sid)
        name = (file.filename or "").lower()
        ext = next((e for e in ALLOWED_EXTENSIONS if name.endswith(e)), None)
        if ext is None:
            raise HTTPException(415, detail="only .pdf and .docx files are supported")
        data = await file.read(cfg.api.max_upload_bytes + 1)
        if len(data) > cfg.api.max_upload_bytes:
            raise HTTPException(413, detail=f"file larger than {cfg.api.max_upload_bytes} bytes")
        if not data:
            raise HTTPException(422, detail="empty file")
        return await asyncio.to_thread(_parse_and_store, sid, data, ext)

    def _parse_and_store(sid: str, data: bytes, ext: str) -> ParsedResume:
        with store.lock(sid):
            rec = store.load(sid)
            with stage_timer(store, sid, "stage1_parse"):
                parsed = ResumeParser(cfg, svc.nlp).parse(data, f"upload{ext}")
            if cfg.privacy.store_original_uploads:
                store.save_upload(sid, data, ext)
            rec.resume, rec.resume_file_type = parsed, ext.lstrip(".")
            rec.match = rec.ats = rec.interview = None
            rec.feedback = []
            store.save(rec)
            return parsed

    @app.post("/api/sessions/{sid}/jd")
    def submit_jd(sid: str, body: JDBody) -> dict[str, Any]:
        with store.lock(sid):
            rec = store.load(sid)
            with stage_timer(store, sid, "stage2_jd_clauses"):
                clauses = jd_clauses(body.jd_text, svc.nlp, cfg)
            rec.jd_text, rec.job_title, rec.clauses = body.jd_text, body.job_title, clauses
            rec.match = rec.ats = rec.interview = None
            rec.feedback = []
            store.save(rec)
            return {"clauses": [c.model_dump() for c in clauses], "K": len(clauses)}

    @app.post("/api/sessions/{sid}/analyze")
    def analyze(sid: str) -> AnalyzeResponse:
        with store.lock(sid):
            rec = store.load(sid)
            require(rec, "resume", "clauses")
            with stage_timer(store, sid, "stage2_match"):
                match, _ = match_resume(rec.resume, rec.clauses, svc.embedder(sid), cfg)
            with stage_timer(store, sid, "stage3_ats"):
                ats = ATSScorer(cfg, svc.nlp).score(rec.resume, rec.jd_text, rec.clauses, rec.job_title, match.M,
                                                    svc.client(rec))
            rec.match, rec.ats = match, ats
            store.save(rec)
            return AnalyzeResponse(match=match, ats=ats)

    # ------------------------------------------------------------------ interview

    def _engine(rec: SessionRecord) -> InterviewEngine:
        return InterviewEngine(cfg, svc.nlp, svc.embedder(rec.session_id), svc.client(rec), svc.registry,
                               rec.resume, rec.clauses)

    @app.post("/api/sessions/{sid}/interview/start")
    def interview_start(sid: str) -> StartResponse:
        with store.lock(sid):
            rec = store.load(sid)
            require(rec, "resume", "clauses")
            if rec.interview is not None:
                raise HTTPException(409, detail="interview already started for this session")
            with stage_timer(store, sid, "stage4_pools"):
                built = PoolBuilder(cfg, svc.nlp, svc.embedder(sid), svc.client(rec), svc.registry).build(
                    rec.resume, rec.clauses, rec.jd_text)
            state = InterviewState.new(built.pools, adaptive=condition_is_adaptive(rec.condition),
                                       events=built.events)
            q = _engine(rec).start(state)
            rec.interview = state.model_dump()
            store.save(rec)
            return StartResponse(question=q, terminated=state.terminated, termination_reason=state.termination_reason,
                                 pool_sizes={k: len(v) for k, v in state.pools.items()}, pool_events=built.events)

    @app.post("/api/sessions/{sid}/interview/answer")
    def interview_answer(sid: str, body: AnswerBody) -> AnswerResponse:
        with store.lock(sid):
            rec = store.load(sid)
            require(rec, "interview")
            state = InterviewState.model_validate(rec.interview)
            asked = state.current_question
            eng = _engine(rec)
            with stage_timer(store, sid, "stage4_turn"):
                turn = eng.answer(state, body.question_id, body.answer)
            targets = [c for c in rec.clauses if c.index_k in set(asked.target_clause_ids)]
            with stage_timer(store, sid, "stage5_feedback"):
                fb = FeedbackEngine(cfg, svc.embedder(sid), svc.client(rec), svc.registry).evaluate(
                    asked, body.answer, turn.answer_id, targets)
            rec.feedback.append(fb)
            rec.interview = state.model_dump()
            if state.terminated and rec.ended_at is None:  # the interview ended on its own: the session ends here
                rec.ended_at = datetime.now(UTC).isoformat()
            store.save(rec)
            if state.terminated:
                export_study(rec, "session_end")
            hidden = rec.condition == "control"
            return AnswerResponse(turn=turn, feedback=None if hidden else fb, feedback_hidden=hidden,
                                  next_question=state.current_question, terminated=state.terminated,
                                  termination_reason=state.termination_reason)

    @app.post("/api/sessions/{sid}/interview/end")
    def interview_end(sid: str) -> dict[str, Any]:
        with store.lock(sid):
            rec = store.load(sid)
            require(rec, "interview")
            state = InterviewState.model_validate(rec.interview)
            _engine(rec).end(state)
            rec.interview = state.model_dump()
            rec.ended_at = datetime.now(UTC).isoformat()
            store.save(rec)
            out: dict[str, Any] = {"terminated": True, "termination_reason": state.termination_reason}
            exported = export_study(rec, "session_end")
            if exported is not None:
                out["study_export"] = exported
            return out

    # ------------------------------------------------------------------ study / report / delete

    @app.post("/api/sessions/{sid}/sus")
    def submit_sus(sid: str, body: SUSBody) -> dict[str, Any]:
        try:
            score = sus_score(body.responses)
        except ValueError as exc:
            raise HTTPException(422, detail=str(exc)) from exc
        with store.lock(sid):
            rec = store.load(sid)
            rec.sus = {"responses": body.responses, "score": score, "submitted_at": datetime.now(UTC).isoformat()}
            store.save(rec)
            exported = export_study(rec, "sus")
        out: dict[str, Any] = {"sus_score": score}
        if exported is not None:
            out["study_export"] = exported
        return out

    @app.post("/api/sessions/{sid}/background")
    def submit_background(sid: str, body: BackgroundAnswers) -> dict[str, Any]:
        with store.lock(sid):
            rec = store.load(sid)
            if not rec.consents.get("background"):
                raise HTTPException(403, detail="the participant did not consent to the background questions")
            store.save_background(sid, rec.participant_id, body.model_dump(exclude_none=True))
        return {"saved": True}

    @app.get("/api/sessions/{sid}/report")
    def report(sid: str) -> dict[str, Any]:
        rec = store.load(sid)
        data = rec.model_dump()
        data["timings"] = store.timings(sid)
        data["generated_at"] = datetime.now(UTC).isoformat()
        return data

    @app.get("/api/sessions/{sid}/timings")
    def timings(sid: str) -> list[dict[str, Any]]:
        return store.timings(sid)

    @app.post("/api/sessions/{sid}/withdrawal-request")
    def withdrawal_request(sid: str) -> dict[str, Any]:
        """Phase P13.3: the participant asks to withdraw. Only a request is recorded (participant ID + date) in
        data/eval/withdrawal_requests.csv; nothing is deleted here — the research team runs `study_tools withdraw`."""
        rec = store.load(sid)
        if not rec.participant_id:
            raise HTTPException(409, detail="this is not a study session, so there is no study to withdraw from")
        path = cfg.path(cfg.study.eval_dir) / "withdrawal_requests.csv"
        today = datetime.now(UTC).date().isoformat()
        with withdrawal_lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            new = not path.exists()
            with path.open("a", encoding="utf-8", newline="") as fh:
                w = csv.writer(fh, lineterminator="\n")
                if new:
                    w.writerow(["participant_id", "date"])
                w.writerow([rec.participant_id, today])
        log.info("withdrawal request recorded session=%s", sid)
        lock = cfg.study.analysis_lock_date
        return {"recorded": True, "participant_id": rec.participant_id, "date": today,
                "analysis_lock_date": lock.isoformat() if lock else None}

    @app.delete("/api/sessions/{sid}")
    def delete_session(sid: str) -> dict[str, Any]:
        with store.lock(sid):
            if not store.delete(sid):
                raise SessionNotFoundError(sid)
        svc.forget(sid)
        log.info("session deleted session=%s", sid)
        return {"deleted": True}

    return app


def app_factory() -> FastAPI:  # for `uvicorn --factory recruitbot.api.app:app_factory`
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    return create_app()

import { useCallback, useEffect, useRef, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { api, ApiError } from "../api";
import { Button, Card, ErrorBox, Loading } from "../components/common";
import { FeedbackPanel } from "../components/Feedback";
import type { FeedbackResult, Question, SessionReport, Turn } from "../types";
import { useStudyPath } from "../App";

interface Entry {
  turn: Turn;
  feedback: FeedbackResult | null;
}

const POOL_LABEL: Record<string, string> = {
  technical: "Technical",
  behavioral: "Behavioral (STAR)",
  situational: "Situational",
  followup: "Follow-up",
};

function Timer() {
  const [secs, setSecs] = useState(0);
  useEffect(() => {
    const t = setInterval(() => setSecs((s) => s + 1), 1000);
    return () => clearInterval(t);
  }, []);
  return <span className="font-mono text-xs text-slate-500">{Math.floor(secs / 60)}:{String(secs % 60).padStart(2, "0")}</span>;
}

export default function Interview() {
  const { sid = "" } = useParams();
  const path = useStudyPath();
  const [entries, setEntries] = useState<Entry[]>([]);
  const [current, setCurrent] = useState<Question | null>(null);
  const [terminated, setTerminated] = useState(false);
  const [reason, setReason] = useState<string | null>(null);
  const [hidden, setHidden] = useState(false);
  const [answer, setAnswer] = useState("");
  const [busy, setBusy] = useState<string | null>("Loading interview…");
  const [error, setError] = useState<string | null>(null);
  const [showTimer, setShowTimer] = useState(false);
  const starting = useRef(false); // runs init once (React StrictMode runs effects twice in development)

  const restore = (r: SessionReport) => {
    const byId = new Map(r.feedback.map((f) => [f.answer_id, f]));
    const iv = r.interview!;
    setHidden(r.condition === "control");
    setEntries(iv.turns.map((t) => ({ turn: t, feedback: r.condition === "control" ? null : byId.get(t.answer_id) ?? null })));
    setCurrent(iv.current_question);
    setTerminated(iv.terminated);
    setReason(iv.termination_reason);
  };

  const init = useCallback(async () => {
    if (starting.current) return;
    starting.current = true;
    setError(null);
    try {
      setBusy("Loading interview…");
      const r = await api.report(sid);
      if (r.interview) {
        restore(r);
      } else {
        setBusy("Preparing your questions (Stage 4). With the local model this can take a few minutes…");
        try {
          const s = await api.startInterview(sid);
          setHidden(r.condition === "control");
          setCurrent(s.question);
          setTerminated(s.terminated);
          setReason(s.termination_reason);
        } catch (e) {
          // Already started (another tab or a repeated request): show the saved interview instead of an error.
          if (e instanceof ApiError && e.status === 409) restore(await api.report(sid));
          else throw e;
        }
      }
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(null);
    }
  }, [sid]);
  useEffect(() => {
    void init();
  }, [init]);

  const send = async () => {
    if (!current) return;
    setError(null);
    setBusy("Scoring your answer (Stage 5)… this can take about a minute with the local model.");
    try {
      const r = await api.answer(sid, current.id, answer);
      setEntries((prev) => [...prev, { turn: r.turn, feedback: r.feedback }]);
      setHidden(r.feedback_hidden);
      setCurrent(r.next_question);
      setTerminated(r.terminated);
      setReason(r.termination_reason);
      setAnswer("");
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(null);
    }
  };

  const end = async () => {
    setBusy("Ending the interview…");
    try {
      await api.endInterview(sid);
      setTerminated(true);
      setCurrent(null);
      setReason("ended_by_user");
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(null);
    }
  };

  return (
    <Card
      title="Mock interview"
      right={
        <label className="text-xs">
          <input type="checkbox" checked={showTimer} onChange={(e) => setShowTimer(e.target.checked)} /> timer {showTimer && <Timer />}
        </label>
      }
    >
      <div className="space-y-4">
        {entries.map(({ turn, feedback }) => (
          <div key={turn.answer_id} className="space-y-2" data-testid="turn">
            <div className="rounded bg-slate-100 p-2">
              <span className="text-xs font-medium text-slate-500">{POOL_LABEL[turn.question.pool]}</span>
              <p>{turn.question.text}</p>
            </div>
            <div className="ml-8 rounded bg-white border p-2 whitespace-pre-wrap">{turn.answer || <em>(no answer)</em>}</div>
            {feedback && <FeedbackPanel feedback={feedback} answer={turn.answer} />}
          </div>
        ))}
        {hidden && entries.length > 0 && (
          <p className="text-sm text-slate-600" data-testid="feedback-hidden">
            Feedback is not shown during practice in this study condition.
          </p>
        )}
        {error && <ErrorBox error={error} />}
        {busy && <Loading label={busy} />}
        {current && !busy && (
          <div className="space-y-2">
            <div className="rounded bg-slate-100 p-2" data-testid="current-question">
              <span className="text-xs font-medium text-slate-500">{POOL_LABEL[current.pool]}</span>
              <p>{current.text}</p>
            </div>
            <textarea className="w-full rounded border p-2 h-32" value={answer} onChange={(e) => setAnswer(e.target.value)}
              placeholder="Type your answer…" data-testid="answer-input" />
            <div className="flex gap-2">
              <Button onClick={send}>Submit answer</Button>
              <Button variant="plain" onClick={end}>End interview</Button>
            </div>
          </div>
        )}
        {terminated && !busy && (
          <p>
            The interview has ended ({reason}).{" "}
            <Link className="underline" to={path(`/report/${sid}`)}>
              See your report →
            </Link>
          </p>
        )}
      </div>
    </Card>
  );
}

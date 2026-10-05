import { createContext, useContext, useEffect, useState } from "react";
import type { ReactNode } from "react";
import { api } from "../api";
import { Button, ErrorBox, Loading } from "./common";

export interface StudyInfo {
  enabled: boolean;
  participantId: string;
  condition: "" | "treatment" | "control";
  sessionIndex: number | null;
  consented: boolean;
}

const StudyCtx = createContext<{ study: StudyInfo; setStudy: (s: StudyInfo) => void } | null>(null);

export function StudyProvider({ enabled, children }: { enabled: boolean; children: ReactNode }) {
  const [study, setStudy] = useState<StudyInfo>({ enabled, participantId: "", condition: "", sessionIndex: null, consented: false });
  return <StudyCtx.Provider value={{ study, setStudy }}>{children}</StudyCtx.Provider>;
}

export function useStudy() {
  const ctx = useContext(StudyCtx);
  if (!ctx) throw new Error("useStudy outside StudyProvider");
  return ctx;
}

export function NotApprovedBanner({ approved }: { approved: boolean }) {
  if (approved) return null;
  return (
    <div role="alert" className="rounded border-2 border-red-500 bg-red-50 p-2 text-center font-bold text-red-700" data-testid="not-approved">
      NOT APPROVED — this consent text has not been approved by an ethics committee. Do not use with real participants.
    </div>
  );
}

/** Study mode (?study=1): participant ID, consent screen, then the normal flow. */
export function StudyGate({ children }: { children: ReactNode }) {
  const { study, setStudy } = useStudy();
  const [consent, setConsent] = useState<{ text: string; approved: boolean } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [pid, setPid] = useState(study.participantId);
  const [condition, setCondition] = useState<StudyInfo["condition"]>(study.condition);
  const [index, setIndex] = useState<string>(study.sessionIndex ? String(study.sessionIndex) : "");

  const load = () => {
    setError(null);
    api.consent().then(setConsent).catch((e: Error) => setError(e.message));
  };
  useEffect(() => {
    if (study.enabled) load();
  }, [study.enabled]);

  if (!study.enabled || study.consented) return <>{children}</>;
  if (error) return <ErrorBox error={error} onRetry={load} />;
  if (!consent) return <Loading label="Loading consent information…" />;
  const ready = pid.trim().length > 0;
  return (
    <div className="space-y-3">
      <NotApprovedBanner approved={consent.approved} />
      <label className="block text-sm">
        Participant ID
        <input className="mt-1 block w-full rounded border p-2" value={pid} onChange={(e) => setPid(e.target.value)} />
      </label>
      <div className="flex gap-4 text-sm">
        <label>
          Condition (from the assignment sheet)
          <select className="ml-2 rounded border p-1" value={condition} onChange={(e) => setCondition(e.target.value as StudyInfo["condition"])}>
            <option value="">not set</option>
            <option value="treatment">treatment</option>
            <option value="control">control</option>
          </select>
        </label>
        <label>
          Session (1–4)
          <input className="ml-2 w-16 rounded border p-1" type="number" min={1} max={4} value={index} onChange={(e) => setIndex(e.target.value)} />
        </label>
      </div>
      <pre className="whitespace-pre-wrap rounded border bg-white p-3 text-sm max-h-96 overflow-y-auto" data-testid="consent-text">
        {consent.text}
      </pre>
      <Button
        disabled={!ready}
        onClick={() =>
          setStudy({ ...study, participantId: pid.trim(), condition, sessionIndex: index ? Number(index) : null, consented: true })
        }
      >
        I agree and want to take part
      </Button>
    </div>
  );
}

const SUS_ITEMS = [
  "I think that I would like to use this system frequently.",
  "I found the system unnecessarily complex.",
  "I thought the system was easy to use.",
  "I think that I would need the support of a technical person to be able to use this system.",
  "I found the various functions in this system were well integrated.",
  "I thought there was too much inconsistency in this system.",
  "I would imagine that most people would learn to use this system very quickly.",
  "I found the system very cumbersome to use.",
  "I felt very confident using the system.",
  "I needed to learn a lot of things before I could get going with this system.",
];

export function SUSForm({ sid }: { sid: string }) {
  const [answers, setAnswers] = useState<(number | null)[]>(Array(10).fill(null));
  const [state, setState] = useState<"idle" | "sending" | "done">("idle");
  const [score, setScore] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  const complete = answers.every((a) => a !== null);
  const submit = () => {
    setState("sending");
    setError(null);
    api
      .submitSUS(sid, answers as number[])
      .then((r) => {
        setScore(r.sus_score);
        setState("done");
      })
      .catch((e: Error) => {
        setError(e.message);
        setState("idle");
      });
  };
  if (state === "done") return <p data-testid="sus-done">Thank you. Your questionnaire was saved (SUS score {String(score)}).</p>;
  return (
    <div className="space-y-2 text-sm">
      <p>Please rate each statement from 1 (strongly disagree) to 5 (strongly agree).</p>
      {SUS_ITEMS.map((item, i) => (
        <fieldset key={i} className="border-t border-slate-100 pt-1">
          <legend>
            {i + 1}. {item}
          </legend>
          {[1, 2, 3, 4, 5].map((v) => (
            <label key={v} className="mr-3">
              <input type="radio" name={`sus-${i}`} value={v} checked={answers[i] === v}
                onChange={() => setAnswers(answers.map((a, j) => (j === i ? v : a)))} /> {v}
            </label>
          ))}
        </fieldset>
      ))}
      {error && <ErrorBox error={error} />}
      <Button disabled={!complete || state === "sending"} onClick={submit}>
        {state === "sending" ? "Saving…" : "Submit questionnaire"}
      </Button>
    </div>
  );
}

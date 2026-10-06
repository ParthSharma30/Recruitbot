import { createContext, useContext, useEffect, useState } from "react";
import type { ReactNode } from "react";
import { api } from "../api";
import type { ScreeningInfo, StudyKind } from "../types";
import { Button, ErrorBox, Loading } from "./common";

export interface StudyInfo {
  enabled: boolean;
  participantId: string;
  study: StudyKind;
  condition: "" | "treatment" | "control";
  sessionIndex: number | null;
  screening: { eligible: boolean; failed_criteria: string[] } | null;
  consents: { background: boolean; fairness_audit: boolean };
  background: Record<string, string | number>;
  consented: boolean;
}

const StudyCtx = createContext<{ study: StudyInfo; setStudy: (s: StudyInfo) => void } | null>(null);

export function StudyProvider({ enabled, children }: { enabled: boolean; children: ReactNode }) {
  const [study, setStudy] = useState<StudyInfo>({
    enabled,
    participantId: "",
    study: "interview",
    condition: "",
    sessionIndex: null,
    screening: null,
    consents: { background: false, fairness_audit: false },
    background: {},
    consented: false,
  });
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

const FIELD_LABELS: Record<string, string> = {
  age_band: "Age band",
  education_level: "Education level",
  work_experience_years: "Years of work experience",
  target_field: "Target field",
  english_proficiency: "Self-rated English proficiency (1–5)",
};

const OPTION_LABEL = (v: string | number) =>
  v === "prefer_not_to_say" ? "Prefer not to say" : String(v).replace(/_/g, " ");

/** Background questionnaire (addendum 12.2): every field optional, no free text. */
export function BackgroundForm({ fields, onDone }: { fields: Record<string, (string | number)[]>; onDone: (a: Record<string, string | number>) => void }) {
  const [answers, setAnswers] = useState<Record<string, string | number>>({});
  return (
    <div className="space-y-2 text-sm" data-testid="background-form">
      <p>These questions are optional. Leave any of them blank, or choose “Prefer not to say”.</p>
      {Object.entries(fields).map(([name, options]) => (
        <label key={name} className="block">
          {FIELD_LABELS[name] ?? name}
          <select
            className="ml-2 rounded border p-1"
            aria-label={FIELD_LABELS[name] ?? name}
            value={answers[name] === undefined ? "" : String(answers[name])}
            onChange={(e) => {
              const raw = e.target.value;
              const next = { ...answers };
              if (raw === "") delete next[name];
              else next[name] = options.find((o) => String(o) === raw) ?? raw;
              setAnswers(next);
            }}
          >
            <option value="">(no answer)</option>
            {options.map((o) => (
              <option key={String(o)} value={String(o)}>
                {OPTION_LABEL(o)}
              </option>
            ))}
          </select>
        </label>
      ))}
      <Button onClick={() => onDone(answers)}>Continue</Button>
    </div>
  );
}

type Step = "identity" | "screening" | "ineligible" | "consent" | "background";

/** Study mode (?study=1): participant ID → screening checklist → consent → optional background → normal flow. */
export function StudyGate({ children }: { children: ReactNode }) {
  const { study, setStudy } = useStudy();
  const [consent, setConsent] = useState<{ text: string; approved: boolean } | null>(null);
  const [info, setInfo] = useState<ScreeningInfo | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [step, setStep] = useState<Step>("identity");
  const [pid, setPid] = useState(study.participantId);
  const [kind, setKind] = useState<StudyKind>(study.study);
  const [condition, setCondition] = useState<StudyInfo["condition"]>(study.condition);
  const [index, setIndex] = useState<string>(study.sessionIndex ? String(study.sessionIndex) : "");
  const [answers, setAnswers] = useState<Record<string, boolean>>({});
  const [screening, setScreening] = useState<StudyInfo["screening"]>(null);
  const [consents, setConsents] = useState(study.consents);
  const [busy, setBusy] = useState(false);

  const load = () => {
    setError(null);
    Promise.all([api.consent(), api.screeningCriteria()])
      .then(([c, s]) => {
        setConsent(c);
        setInfo(s);
      })
      .catch((e: Error) => setError(e.message));
  };
  useEffect(() => {
    if (study.enabled) load();
  }, [study.enabled]);

  if (!study.enabled || study.consented) return <>{children}</>;
  if (error) return <ErrorBox error={error} onRetry={load} />;
  if (!consent || !info) return <Loading label="Loading study information…" />;

  const criteria = info.criteria.filter((c) => c.studies.includes(kind));
  const finish = (background: Record<string, string | number>) =>
    setStudy({
      ...study,
      participantId: pid.trim(),
      study: kind,
      condition: kind === "interview" ? condition : "",
      sessionIndex: index ? Number(index) : null,
      screening,
      consents,
      background,
      consented: true,
    });

  if (step === "identity")
    return (
      <div className="space-y-3">
        <label className="block text-sm">
          Participant ID
          <input className="mt-1 block w-full rounded border p-2" value={pid} onChange={(e) => setPid(e.target.value)} />
        </label>
        <div className="flex flex-wrap gap-4 text-sm">
          <label>
            Study
            <select className="ml-2 rounded border p-1" value={kind} onChange={(e) => setKind(e.target.value as StudyKind)}>
              <option value="interview">interview study</option>
              <option value="resume">resume study</option>
            </select>
          </label>
          {kind === "interview" && (
            <>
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
            </>
          )}
        </div>
        <Button disabled={!pid.trim()} onClick={() => setStep("screening")}>
          Next: eligibility check
        </Button>
      </div>
    );

  if (step === "screening") {
    const complete = criteria.every((c) => answers[c.id] !== undefined);
    const submit = () => {
      setBusy(true);
      setError(null);
      api
        .screening(kind, Object.fromEntries(criteria.map((c) => [c.id, answers[c.id] as boolean])))
        .then((r) => {
          setScreening(r);
          setStep(r.eligible ? "consent" : "ineligible");
        })
        .catch((e: Error) => setError(e.message))
        .finally(() => setBusy(false));
    };
    return (
      <div className="space-y-2 text-sm" data-testid="screening">
        <p className="font-medium">Eligibility check — please answer every statement.</p>
        {criteria.map((c) => (
          <fieldset key={c.id} className="border-t border-slate-100 pt-1">
            <legend>{c.text}</legend>
            {[true, false].map((v) => (
              <label key={String(v)} className="mr-4">
                <input type="radio" name={c.id} checked={answers[c.id] === v} onChange={() => setAnswers({ ...answers, [c.id]: v })} />{" "}
                {v ? "Yes" : "No"}
              </label>
            ))}
          </fieldset>
        ))}
        <Button disabled={!complete || busy} onClick={submit}>
          {busy ? "Checking…" : "Check eligibility"}
        </Button>
      </div>
    );
  }

  if (step === "ineligible")
    return (
      <div role="alert" className="rounded border p-3 text-sm" data-testid="ineligible">
        Thank you for your interest. Based on your answers you are not eligible for this study, so you cannot be
        enrolled. No other information from this check has been stored.
      </div>
    );

  if (step === "consent")
    return (
      <div className="space-y-3">
        <NotApprovedBanner approved={consent.approved} />
        <pre className="whitespace-pre-wrap rounded border bg-white p-3 text-sm max-h-96 overflow-y-auto" data-testid="consent-text">
          {consent.text}
        </pre>
        <div className="space-y-1 text-sm">
          <label className="block">
            <input type="checkbox" checked={consents.background} onChange={(e) => setConsents({ ...consents, background: e.target.checked })} />{" "}
            Optional: I agree to answer a few background questions (age band, education, experience, target field, English).
          </label>
          <label className="block">
            <input type="checkbox" checked={consents.fairness_audit} onChange={(e) => setConsents({ ...consents, fairness_audit: e.target.checked })} />{" "}
            Optional: my de-identified resume may be used in the fairness audit.
          </label>
        </div>
        <Button onClick={() => (consents.background ? setStep("background") : finish({}))}>I agree and want to take part</Button>
      </div>
    );

  return <BackgroundForm fields={info.background_fields} onDone={finish} />;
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

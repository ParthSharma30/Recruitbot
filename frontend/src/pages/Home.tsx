import { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { api } from "../api";
import { Button, Card, ErrorBox, Loading } from "../components/common";
import { useStudy } from "../components/Study";
import { useStudyPath } from "../App";

type Step = "idle" | "session" | "upload" | "jd" | "analyze";
const STEP_LABEL: Record<Step, string> = {
  idle: "",
  session: "Creating a session…",
  upload: "Reading your resume (Stage 1)…",
  jd: "Splitting the job description into clauses…",
  analyze: "Matching and ATS scoring (Stages 2–3). With the local model this can take a minute or two…",
};

export default function Home() {
  const nav = useNavigate();
  const path = useStudyPath();
  const { study } = useStudy();
  const [file, setFile] = useState<File | null>(null);
  const [jd, setJd] = useState("");
  const [title, setTitle] = useState("");
  const [allowCloud, setAllowCloud] = useState(false);
  const [cloudAvailable, setCloudAvailable] = useState<boolean | null>(null);
  const [configError, setConfigError] = useState<string | null>(null);
  const [step, setStep] = useState<Step>("idle");
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api
      .config()
      .then((c) => setCloudAvailable(c.cloud_available))
      .catch((e: Error) => setConfigError(e.message));
  }, []);

  const run = async () => {
    if (!file || !jd.trim()) return;
    setError(null);
    try {
      setStep("session");
      const { session_id } = await api.createSession({
        allow_cloud: allowCloud,
        ...(study.enabled
          ? {
              participant_id: study.participantId,
              study: study.study,
              consents: study.consents,
              ...(study.screening ? { screening: study.screening } : {}),
              ...(study.condition ? { condition: study.condition } : {}),
              ...(study.sessionIndex ? { session_index: study.sessionIndex } : {}),
            }
          : {}),
      });
      if (study.enabled && study.consents.background && Object.keys(study.background).length > 0) {
        await api.submitBackground(session_id, study.background);
      }
      setStep("upload");
      await api.uploadResume(session_id, file);
      setStep("jd");
      await api.submitJD(session_id, jd, title);
      setStep("analyze");
      await api.analyze(session_id);
      nav(path(`/analysis/${session_id}`));
    } catch (e) {
      setError((e as Error).message);
      setStep("idle");
    }
  };

  const busy = step !== "idle";
  return (
    <Card title="Upload your resume and the job description">
      {configError && <ErrorBox error={configError} />}
      <div className="space-y-3">
        <label className="block text-sm">
          Resume (PDF or DOCX, max 5 MB)
          <input className="mt-1 block" type="file" accept=".pdf,.docx" disabled={busy}
            onChange={(e) => setFile(e.target.files?.[0] ?? null)} data-testid="resume-input" />
        </label>
        <label className="block text-sm">
          Job title (optional)
          <input className="mt-1 block w-full rounded border p-2" value={title} disabled={busy} onChange={(e) => setTitle(e.target.value)} />
        </label>
        <label className="block text-sm">
          Job description
          <textarea className="mt-1 block w-full rounded border p-2 h-48" value={jd} disabled={busy}
            onChange={(e) => setJd(e.target.value)} data-testid="jd-input" />
        </label>
        <fieldset className="rounded border p-3 text-sm">
          <legend className="px-1">Model</legend>
          <label className="mr-4">
            <input type="radio" checked={!allowCloud} onChange={() => setAllowCloud(false)} disabled={busy} /> Run locally (default)
          </label>
          <label>
            <input type="radio" checked={allowCloud} onChange={() => setAllowCloud(true)}
              disabled={busy || cloudAvailable !== true} data-testid="cloud-toggle" /> Allow cloud model
            {cloudAvailable === false && <span className="ml-1 text-xs text-slate-500">(not configured on this server)</span>}
          </label>
          {allowCloud && (
            <p role="alert" className="mt-2 rounded bg-amber-50 p-2 text-amber-900" data-testid="cloud-warning">
              Warning: with the cloud model enabled, your resume text, the job description and your interview answers will be
              sent to OpenAI for processing. Keep the default to process everything on this computer.
            </p>
          )}
        </fieldset>
        {error && <ErrorBox error={error} />}
        {busy && <Loading label={STEP_LABEL[step]} />}
        <Button disabled={busy || !file || !jd.trim()} onClick={run}>
          Analyze
        </Button>
      </div>
    </Card>
  );
}

import { useCallback, useEffect, useState } from "react";
import { useNavigate, useParams } from "react-router-dom";
import { api } from "../api";
import { Button, Card, ErrorBox, Loading, Num } from "../components/common";
import { ScoresDisplay } from "../components/Scores";
import { SUSForm, useStudy } from "../components/Study";
import type { SessionReport } from "../types";
import { useStudyPath } from "../App";

export default function Report() {
  const { sid = "" } = useParams();
  const nav = useNavigate();
  const path = useStudyPath();
  const { study } = useStudy();
  const [report, setReport] = useState<SessionReport | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [deleting, setDeleting] = useState(false);

  const load = useCallback(() => {
    setError(null);
    api.report(sid).then(setReport).catch((e: Error) => setError(e.message));
  }, [sid]);
  useEffect(load, [load]);

  const exportJson = () => {
    if (!report) return;
    const blob = new Blob([JSON.stringify(report, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `recruitbot-session-${sid}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const remove = async () => {
    const message = report?.participant_id
      ? "Delete the working copy of this session from the server? This cannot be undone. Study sessions are also " +
        "saved for the researchers (contact details removed) when the session ends and when you submit the " +
        "questionnaire; this button does not delete that copy. To have it deleted, withdraw from the study by " +
        "contacting the research team with your participant ID."
      : "Delete all data of this session from the server? This cannot be undone.";
    if (!window.confirm(message)) return;
    setDeleting(true);
    try {
      await api.deleteSession(sid);
      nav(path("/"), { replace: true });
    } catch (e) {
      setError((e as Error).message);
      setDeleting(false);
    }
  };

  if (error) return <ErrorBox error={error} onRetry={load} />;
  if (!report) return <Loading label="Loading report…" />;
  const iv = report.interview;
  const hidden = report.condition === "control";
  return (
    <div>
      <Card
        title="Session report"
        right={
          <div className="flex gap-2">
            <Button variant="plain" onClick={exportJson}>Export JSON</Button>
            <Button variant="danger" onClick={remove} disabled={deleting}>
              {deleting ? "Deleting…" : "Delete my data"}
            </Button>
          </div>
        }
      >
        <p className="text-sm text-slate-600">
          Session {report.session_id} · model: {report.provider} · created {report.created_at}
        </p>
        {report.match && report.ats && <ScoresDisplay match={report.match} ats={report.ats} />}
      </Card>
      {iv && (
        <Card title="Interview summary">
          <p className="text-sm">
            {iv.turns.length} answer(s), {iv.main_asked} completed main question(s){iv.terminated ? `, ended (${iv.termination_reason})` : ""}.
          </p>
          {!hidden && report.feedback.length > 0 && (
            <table className="mt-2 w-full text-sm">
              <thead>
                <tr className="text-left text-slate-500">
                  <th className="p-1">Question</th>
                  <th className="p-1">D_str</th>
                  <th className="p-1">D_rel</th>
                  <th className="p-1">D_spc</th>
                  <th className="p-1">D_con</th>
                  <th className="p-1">D_comp</th>
                  <th className="p-1">BERTScore</th>
                </tr>
              </thead>
              <tbody>
                {report.feedback.map((f) => (
                  <tr key={f.answer_id} className="border-t border-slate-100">
                    <td className="p-1">{f.question_id} ({f.pool})</td>
                    <td className="p-1"><Num value={f.D_str} /></td>
                    <td className="p-1"><Num value={f.D_rel} /></td>
                    <td className="p-1"><Num value={f.D_spc} /></td>
                    <td className="p-1"><Num value={f.D_con} /></td>
                    <td className="p-1"><Num value={f.D_comp} /></td>
                    <td className="p-1"><Num value={f.bertscore_f1} /></td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </Card>
      )}
      <Card title="Stage latency on this machine">
        <ul className="text-sm">
          {report.timings.map((t, i) => (
            <li key={i}>
              {t.stage}: <Num value={t.ms} /> ms
            </li>
          ))}
        </ul>
      </Card>
      {study.enabled && (
        <Card title="Usability questionnaire (SUS)">
          {report.sus ? <p>Questionnaire already submitted (SUS score {String(report.sus.score)}).</p> : <SUSForm sid={sid} />}
        </Card>
      )}
    </div>
  );
}

import { useCallback, useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { api } from "../api";
import { Card, ErrorBox, Loading } from "../components/common";
import { SectionList } from "../components/Resume";
import { CriteriaTable, GapList, ScoresDisplay } from "../components/Scores";
import type { SessionReport } from "../types";
import { useStudyPath } from "../App";

export default function Analysis() {
  const { sid = "" } = useParams();
  const path = useStudyPath();
  const [report, setReport] = useState<SessionReport | null>(null);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(() => {
    setError(null);
    api.report(sid).then(setReport).catch((e: Error) => setError(e.message));
  }, [sid]);
  useEffect(load, [load]);

  if (error) return <ErrorBox error={error} onRetry={load} />;
  if (!report) return <Loading label="Loading analysis…" />;
  if (!report.resume || !report.match || !report.ats) return <ErrorBox error="This session has not been analyzed yet." />;
  return (
    <div>
      <Card title="Scores" right={<Link className="text-sm underline" to={path(`/interview/${sid}`)}>Start the mock interview →</Link>}>
        <ScoresDisplay match={report.match} ats={report.ats} />
      </Card>
      <Card title="Gaps ranked by WSGS">
        <GapList gaps={report.match.gap_list} />
      </Card>
      <Card title="ATS criteria (18)">
        <CriteriaTable ats={report.ats} />
      </Card>
      <Card title="Parsed resume">
        <SectionList resume={report.resume} />
      </Card>
    </div>
  );
}

import type { ATSResult, CriterionResult, GapItem, MatchResult } from "../types";
import { Num } from "./common";

/** Headline scores: M, A, κ, CRI and the readiness label — all exactly as computed by the backend. */
export function ScoresDisplay({ match, ats }: { match: MatchResult; ats: ATSResult }) {
  const items: { label: string; value: number; id: string; hint: string }[] = [
    { label: "Match score M", value: match.M, id: "score-M", hint: "mean best clause similarity, 0–1" },
    { label: "ATS score A", value: ats.A, id: "score-A", hint: "weighted 18 criteria, 0–100" },
    { label: "Keyword coverage κ", value: ats.kappa, id: "score-kappa", hint: "share of JD keywords found, 0–1" },
    { label: "CRI", value: ats.CRI, id: "score-CRI", hint: "0.55·M + 0.45·A/100" },
  ];
  return (
    <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
      {items.map((it) => (
        <div key={it.id} className="rounded border border-slate-200 p-3">
          <div className="text-xs uppercase text-slate-500">{it.label}</div>
          <div className="text-xl">
            <Num value={it.value} testId={it.id} />
          </div>
          <div className="text-xs text-slate-500">{it.hint}</div>
        </div>
      ))}
      <div className="col-span-2 md:col-span-4 text-sm">
        Readiness:{" "}
        <span
          data-testid="readiness"
          className={`rounded px-2 py-0.5 font-medium ${
            ats.readiness_label === "high" ? "bg-green-100 text-green-800" : "bg-amber-100 text-amber-800"
          }`}
        >
          {ats.readiness_label === "high" ? "high (CRI > 0.75)" : "not high (CRI ≤ 0.75)"}
        </span>
      </div>
    </div>
  );
}

export function CriteriaTable({ ats }: { ats: ATSResult }) {
  return (
    <div className="overflow-x-auto">
      {!ats.llm_explanations_valid && (
        <p className="text-sm text-slate-600 mb-2" data-testid="advice-invalid">
          LLM advice unavailable ({ats.llm_advice_status}); showing rule evidence only.
        </p>
      )}
      <table className="w-full text-sm">
        <thead>
          <tr className="text-left text-slate-500">
            <th className="p-1">ID</th>
            <th className="p-1">Criterion</th>
            <th className="p-1">x</th>
            <th className="p-1">weight</th>
            <th className="p-1">Evidence</th>
          </tr>
        </thead>
        <tbody>
          {ats.criteria.map((c: CriterionResult) => (
            <tr key={c.id} className="border-t border-slate-100 align-top" data-testid={`criterion-${c.id}`}>
              <td className="p-1 font-mono">{c.id}</td>
              <td className="p-1">
                {c.name}
                <span className={`ml-2 text-xs ${c.passed ? "text-green-700" : "text-red-700"}`}>
                  {c.passed ? "pass" : "fail"}
                </span>
              </td>
              <td className="p-1">
                <Num value={c.x} testId={`x-${c.id}`} />
              </td>
              <td className="p-1">
                <Num value={c.weight} />
              </td>
              <td className="p-1">
                <div>{c.evidence}</div>
                {ats.llm_explanations_valid && c.llm_advice && (
                  <div className="mt-1 text-indigo-800" data-testid={`advice-${c.id}`}>
                    Advice: {c.llm_advice}
                  </div>
                )}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      <div className="mt-3 text-sm text-slate-600">
        Category scores (0–100):{" "}
        {Object.entries(ats.category_subtotals).map(([k, v]) => (
          <span key={k} className="mr-3">
            {k}: <Num value={v} />
          </span>
        ))}
      </div>
    </div>
  );
}

export function GapList({ gaps }: { gaps: GapItem[] }) {
  if (gaps.length === 0) return <p className="text-sm text-slate-600">No gaps: every JD clause has ŝ ≥ τ.</p>;
  return (
    <ol className="space-y-2 text-sm">
      {gaps.map((g) => (
        <li key={g.index_k} className="rounded border border-slate-200 p-2" data-testid={`gap-${g.index_k}`}>
          <div>
            <span className="font-mono text-slate-500">#{g.index_k}</span> {g.clause_text}
          </div>
          <div className="text-xs text-slate-600 mt-1">
            WSGS <Num value={g.wsgs} /> · ŝ <Num value={g.s_hat} /> · w <Num value={g.w_k} />
          </div>
          <div className="text-xs text-slate-600">Best resume match: “{g.best_resume_text}”</div>
        </li>
      ))}
    </ol>
  );
}

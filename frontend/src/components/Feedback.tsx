import { useState } from "react";
import type { FeedbackResult, StarSpans } from "../types";
import { Num } from "./common";

const STAR_STYLE: Record<keyof StarSpans, string> = {
  situation: "bg-sky-100",
  task: "bg-amber-100",
  action: "bg-emerald-100",
  result: "bg-pink-100",
};

/** Highlights the verbatim STAR spans inside the (whitespace-normalized) answer. */
export function starParts(answer: string, spans: StarSpans) {
  const text = answer.split(/\s+/).filter(Boolean).join(" ");
  const marks: { start: number; end: number; key: keyof StarSpans }[] = [];
  (Object.keys(STAR_STYLE) as (keyof StarSpans)[]).forEach((key) => {
    const span = spans[key];
    if (!span) return;
    const start = text.indexOf(span);
    if (start >= 0) marks.push({ start, end: start + span.length, key });
  });
  marks.sort((a, b) => a.start - b.start);
  const parts: { text: string; key?: keyof StarSpans }[] = [];
  let pos = 0;
  for (const m of marks) {
    if (m.start < pos) continue;
    if (m.start > pos) parts.push({ text: text.slice(pos, m.start) });
    parts.push({ text: text.slice(m.start, m.end), key: m.key });
    pos = m.end;
  }
  if (pos < text.length) parts.push({ text: text.slice(pos) });
  return parts;
}

export function FeedbackPanel({ feedback, answer }: { feedback: FeedbackResult; answer: string }) {
  const [showRef, setShowRef] = useState(false);
  const dims: { label: string; value: number | null; id: string }[] = [
    { label: "Structure D_str", value: feedback.D_str, id: "D_str" },
    { label: "Relevance D_rel", value: feedback.D_rel, id: "D_rel" },
    { label: "Specificity D_spc", value: feedback.D_spc, id: "D_spc" },
    { label: "Confidence D_con", value: feedback.D_con, id: "D_con" },
  ];
  return (
    <div className="rounded border border-indigo-200 bg-indigo-50/40 p-3 text-sm space-y-2" data-testid="feedback">
      <div className="grid grid-cols-2 md:grid-cols-5 gap-2">
        {dims.map((d) => (
          <div key={d.id}>
            <div className="text-xs text-slate-500">{d.label}</div>
            <Num value={d.value} testId={`dim-${d.id}`} />
          </div>
        ))}
        <div>
          <div className="text-xs text-slate-500">Composite D_comp</div>
          <Num value={feedback.D_comp} testId="dim-D_comp" />
        </div>
      </div>
      <div className="text-xs text-slate-600">
        SCS <Num value={feedback.SCS} testId="scs" /> · {feedback.n_metric} quantified detail(s) · {feedback.n_hedge} hedge(s) ·{" "}
        {feedback.n_filler} filler(s) · {feedback.n_tokens} words
        {!feedback.star_extraction_valid && <span className="ml-2 text-red-700">STAR extraction failed — structure not scored</span>}
      </div>
      <div>
        <div className="text-xs text-slate-500 mb-1">
          STAR spans in your answer:{" "}
          {(Object.keys(STAR_STYLE) as (keyof StarSpans)[]).map((k) => (
            <span key={k} className={`mr-1 rounded px-1 ${STAR_STYLE[k]}`}>
              {k} ({feedback.star_validation_flags[k] ?? "—"})
            </span>
          ))}
        </div>
        <p data-testid="star-answer">
          {starParts(answer, feedback.star_spans).map((p, i) =>
            p.key ? (
              <mark key={i} className={`rounded ${STAR_STYLE[p.key]}`} title={p.key}>
                {p.text}
              </mark>
            ) : (
              <span key={i}>{p.text}</span>
            ),
          )}
        </p>
      </div>
      <p data-testid="explanation">
        <span className="text-xs text-slate-500">Coaching ({feedback.explanation_source}): </span>
        {feedback.explanation}
      </p>
      <div>
        <button className="text-xs underline" onClick={() => setShowRef(!showRef)} aria-expanded={showRef}>
          {showRef ? "Hide" : "Show"} reference answer
        </button>
        {showRef && (
          <div className="mt-1">
            {feedback.reference_answer ? (
              <p className="italic">{feedback.reference_answer}</p>
            ) : (
              <p className="text-slate-600">No valid reference answer ({feedback.reference_status}).</p>
            )}
          </div>
        )}
        <div className="text-xs text-slate-600 mt-1">
          BERTScore F1 (semantic similarity to the reference answer): <Num value={feedback.bertscore_f1} testId="bertscore" />
        </div>
      </div>
    </div>
  );
}

import { useState } from "react";
import type { Entity, EntityLabel, ParsedResume, Section } from "../types";

export const LABEL_STYLE: Record<EntityLabel, string> = {
  ORG: "bg-sky-100 text-sky-900",
  DATE: "bg-amber-100 text-amber-900",
  GPE: "bg-emerald-100 text-emerald-900",
  PERSON: "bg-pink-100 text-pink-900",
  SKILL: "bg-indigo-100 text-indigo-900",
  DEGREE: "bg-purple-100 text-purple-900",
};

/** Splits ``text`` (which starts at ``offset`` in the full resume text) into plain and highlighted pieces. */
export function highlightEntities(text: string, offset: number, entities: Entity[]) {
  const inside = entities
    .filter((e) => e.start_char >= offset && e.end_char <= offset + text.length)
    .sort((a, b) => a.start_char - b.start_char);
  const parts: { text: string; label?: EntityLabel }[] = [];
  let pos = 0;
  for (const e of inside) {
    const s = e.start_char - offset;
    if (s < pos) continue; // overlapping span: keep the first
    if (s > pos) parts.push({ text: text.slice(pos, s) });
    parts.push({ text: text.slice(s, e.end_char - offset), label: e.label });
    pos = e.end_char - offset;
  }
  if (pos < text.length) parts.push({ text: text.slice(pos) });
  return parts;
}

function bodyOffset(resume: ParsedResume, section: Section): number {
  const start = section.raw_header ? section.start_line + 1 : section.start_line;
  let off = 0;
  for (let i = 0; i < start; i++) off += (resume.lines[i] ?? "").length + 1;
  return off;
}

export function EntityLegend() {
  return (
    <div className="flex flex-wrap gap-2 text-xs my-2">
      {(Object.keys(LABEL_STYLE) as EntityLabel[]).map((l) => (
        <span key={l} className={`rounded px-1.5 py-0.5 ${LABEL_STYLE[l]}`}>
          {l}
        </span>
      ))}
    </div>
  );
}

export function SectionList({ resume }: { resume: ParsedResume }) {
  const [open, setOpen] = useState<Record<number, boolean>>({});
  return (
    <div>
      <EntityLegend />
      {resume.sections.map((s, i) => {
        const isOpen = open[i] ?? false;
        const parts = highlightEntities(s.text, bodyOffset(resume, s), resume.entities);
        return (
          <div key={i} className="border-t border-slate-100 py-1">
            <button
              className="w-full text-left text-sm font-medium"
              aria-expanded={isOpen}
              onClick={() => setOpen({ ...open, [i]: !isOpen })}
            >
              {isOpen ? "▾" : "▸"} {s.canonical_name}
              {s.raw_header && <span className="ml-2 text-xs text-slate-500">“{s.raw_header}” σ = {String(s.header_score)}</span>}
            </button>
            {isOpen && (
              <pre className="whitespace-pre-wrap font-sans text-sm pl-4 py-1" data-testid={`section-${s.canonical_name}`}>
                {parts.map((p, j) =>
                  p.label ? (
                    <mark key={j} className={`rounded px-0.5 ${LABEL_STYLE[p.label]}`} title={p.label}>
                      {p.text}
                    </mark>
                  ) : (
                    <span key={j}>{p.text}</span>
                  ),
                )}
              </pre>
            )}
          </div>
        );
      })}
      {resume.warnings.length > 0 && (
        <ul className="mt-2 text-xs text-amber-800 list-disc pl-5">
          {resume.warnings.map((w, i) => (
            <li key={i}>{w}</li>
          ))}
        </ul>
      )}
    </div>
  );
}

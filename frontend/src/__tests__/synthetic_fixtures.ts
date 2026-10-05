// SYNTHETIC test fixtures (test-only; never used by production code). Numbers are arbitrary test inputs.
import type { ATSResult, CriterionResult, FeedbackResult, MatchResult } from "../types";

const ids = ["F1", "F2", "F3", "F4", "F5", "K1", "K2", "K3", "K4", "P1", "P2", "P3", "P4", "P5", "L1", "L2", "L3", "L4"];

function category(id: string): CriterionResult["category"] {
  if (id.startsWith("F")) return "formatting";
  if (id.startsWith("K")) return "keyword";
  if (id.startsWith("P")) return "achievement";
  return "language";
}

export function syntheticCriteria(): CriterionResult[] {
  return ids.map((id, i) => ({
    id,
    name: `Synthetic ${id}`,
    category: category(id),
    scoring_type: "ratio",
    raw_value: i / 17,
    x: i / 17,
    weight: id.startsWith("K") ? 0.075 : 0.05,
    evidence: `synthetic evidence ${id}`,
    passed: i / 17 >= 0.5,
    llm_advice: i / 17 < 0.5 ? `synthetic advice ${id}` : null,
  }));
}

export const syntheticMatch: MatchResult = {
  M: 0.3141553043416606,
  clauses: [{ index_k: 1, text: "synthetic clause", is_requirement_signal: true, weight_w_k: 1 }],
  s_hat: [0.123456789],
  best_resume_unit_id: ["b1"],
  wsgs: [0.27654321],
  gap_list: [
    {
      index_k: 1,
      clause_text: "synthetic clause",
      s_hat: 0.123456789,
      w_k: 1,
      wsgs: 0.27654321,
      best_resume_unit_id: "b1",
      best_resume_text: "synthetic bullet",
    },
  ],
  resume_units: [{ id: "b1", kind: "experience_bullet", text: "synthetic bullet" }],
};

export function syntheticATS(valid = true): ATSResult {
  return {
    A: 68.51824875773133,
    kappa: 0.15384615384615385,
    criteria: syntheticCriteria(),
    category_subtotals: { formatting: 91.42857142857142, keyword: 42.69, achievement: 62.5, language: 86.1 },
    llm_explanations_valid: valid,
    llm_advice_status: valid ? "valid" : "invalid: synthetic failure",
    CRI: 0.4811175367977043,
    readiness_label: "not_high",
    keywords: { K_JD: [], K_res: [], matched: [] },
  };
}

export const syntheticAnswer = "We had an outage. I rolled back the release. Errors fell 90%.";

export function syntheticFeedback(overrides: Partial<FeedbackResult> = {}): FeedbackResult {
  return {
    answer_id: "a1",
    question_id: "q1",
    pool: "behavioral",
    star_spans: { situation: "We had an outage.", task: "", action: "I rolled back the release.", result: "Errors fell 90%." },
    star_validation_flags: { situation: "verbatim", task: "empty", action: "verbatim", result: "verbatim" },
    star_extraction_valid: true,
    SCS: 0.8,
    D_str: 8,
    D_rel: 6.123456789,
    D_spc: 3.3333333333333335,
    D_con: 9.4,
    D_comp: 6.714197530583333,
    unclipped: {},
    n_metric: 1,
    n_hedge: 0,
    n_filler: 0,
    n_tokens: 12,
    answer_empty: false,
    reference_answer: "Synthetic reference answer.",
    reference_status: "valid",
    bertscore_f1: 0.8435946106910706,
    explanation: "Synthetic explanation.",
    explanation_source: "llm",
    ...overrides,
  };
}

// TypeScript mirrors of backend/recruitbot/schemas.py (spec Section 5). Values are displayed exactly as received.

export type EntityLabel = "ORG" | "DATE" | "GPE" | "PERSON" | "SKILL" | "DEGREE";
export type PoolName = "technical" | "behavioral" | "situational" | "followup";

export interface Entity {
  text: string;
  label: EntityLabel;
  start_char: number;
  end_char: number;
  section: string;
  source: string;
}

export interface Section {
  canonical_name: string;
  raw_header: string;
  header_score: number;
  start_line: number;
  end_line: number;
  text: string;
}

export interface ParsedResume {
  doc_id: string;
  file_type: "pdf" | "docx";
  page_count: number;
  page_count_estimated: boolean;
  extracted_char_count: number;
  word_count: number;
  file_format_valid: boolean;
  lines: string[];
  text: string;
  sections: Section[];
  entities: Entity[];
  bullets: { id: string; section: string; text: string; entry_id: string | null }[];
  experience_entries: { id: string; title: string; company: string | null; dates: string[]; bullet_ids: string[] }[];
  contact: { email: string | null; phone: string | null; links: string[] };
  fonts: string[];
  warnings: string[];
}

export interface JDClause {
  index_k: number;
  text: string;
  is_requirement_signal: boolean;
  weight_w_k: number;
}

export interface GapItem {
  index_k: number;
  clause_text: string;
  s_hat: number;
  w_k: number;
  wsgs: number;
  best_resume_unit_id: string;
  best_resume_text: string;
}

export interface MatchResult {
  M: number;
  clauses: JDClause[];
  s_hat: number[];
  best_resume_unit_id: string[];
  wsgs: number[];
  gap_list: GapItem[];
  resume_units: { id: string; kind: string; text: string }[];
}

export interface CriterionResult {
  id: string;
  name: string;
  category: "formatting" | "keyword" | "achievement" | "language";
  scoring_type: "binary" | "count" | "ratio";
  raw_value: number | null;
  x: number;
  weight: number;
  evidence: string;
  passed: boolean;
  llm_advice: string | null;
}

export interface ATSResult {
  A: number;
  kappa: number;
  criteria: CriterionResult[];
  category_subtotals: Record<string, number>;
  llm_explanations_valid: boolean;
  llm_advice_status: string;
  CRI: number;
  readiness_label: "high" | "not_high";
  keywords: { K_JD: string[]; K_res: string[]; matched: string[] };
}

export interface Question {
  id: string;
  pool: PoolName;
  text: string;
  target_clause_ids: number[];
  parent_question_id: string | null;
}

export interface Turn {
  question: Question;
  answer: string;
  answer_id: string;
  answer_wsgs_max: number | null;
  answer_empty: boolean;
  followup_triggered: boolean;
  timestamp: string;
  gap_clause_k: number | null;
  followup_error: string | null;
}

export interface StarSpans {
  situation: string;
  task: string;
  action: string;
  result: string;
}

export interface FeedbackResult {
  answer_id: string;
  question_id: string;
  pool: PoolName;
  star_spans: StarSpans;
  star_validation_flags: Record<string, string>;
  star_extraction_valid: boolean;
  SCS: number | null;
  D_str: number | null;
  D_rel: number;
  D_spc: number;
  D_con: number;
  D_comp: number | null;
  unclipped: Record<string, number>;
  n_metric: number;
  n_hedge: number;
  n_filler: number;
  n_tokens: number;
  answer_empty: boolean;
  reference_answer: string | null;
  reference_status: string;
  bertscore_f1: number | null;
  explanation: string;
  explanation_source: "llm" | "template";
}

export interface InterviewStateDump {
  pools: Record<string, Question[]>;
  current_question: Question | null;
  turns: Turn[];
  terminated: boolean;
  termination_reason: string | null;
  main_asked: number;
  adaptive: boolean;
}

export interface SessionReport {
  session_id: string;
  created_at: string;
  participant_id: string | null;
  condition: "treatment" | "control" | null;
  session_index: number | null;
  allow_cloud: boolean;
  provider: string;
  resume: ParsedResume | null;
  jd_text: string | null;
  job_title: string | null;
  clauses: JDClause[] | null;
  match: MatchResult | null;
  ats: ATSResult | null;
  interview: InterviewStateDump | null;
  feedback: FeedbackResult[];
  sus: { responses: number[]; score: number } | null;
  timings: { stage: string; ms: number; at: string }[];
}

export interface StartResponse {
  question: Question | null;
  terminated: boolean;
  termination_reason: string | null;
  pool_sizes: Record<string, number>;
}

export interface AnswerResponse {
  turn: Turn;
  feedback: FeedbackResult | null;
  feedback_hidden: boolean;
  next_question: Question | null;
  terminated: boolean;
  termination_reason: string | null;
}

// ---------------------------------------------------------------- study mode (addendum 12.2)

export type StudyKind = "interview" | "resume";

export interface ScreeningCriterion {
  id: string;
  kind: "inclusion" | "exclusion";
  studies: StudyKind[];
  text: string;
}

export interface ScreeningInfo {
  criteria: ScreeningCriterion[];
  background_fields: Record<string, (string | number)[]>;
}

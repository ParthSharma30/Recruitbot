// Thin typed client for the RecruitBot API. Every number shown in the UI comes from these responses.
import type {
  AnswerResponse,
  ATSResult,
  MatchResult,
  ParsedResume,
  ScreeningInfo,
  SessionReport,
  StartResponse,
  StudyKind,
} from "./types";

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(path, init);
  } catch {
    throw new ApiError(0, "Cannot reach the RecruitBot server. Is the backend running (make run)?");
  }
  const text = await res.text();
  let body: unknown = null;
  if (text) {
    try {
      body = JSON.parse(text);
    } catch {
      body = text;
    }
  }
  if (!res.ok) {
    const detail =
      body && typeof body === "object" && "detail" in body
        ? JSON.stringify((body as { detail: unknown }).detail).replace(/^"|"$/g, "")
        : `HTTP ${res.status}`;
    throw new ApiError(res.status, detail);
  }
  return body as T;
}

const json = (method: string, body?: unknown): RequestInit => ({
  method,
  headers: { "Content-Type": "application/json" },
  body: body === undefined ? undefined : JSON.stringify(body),
});

export const api = {
  config: () =>
    request<{ cloud_available: boolean; study: { consent_approved: boolean; analysis_lock_date?: string | null } }>(
      "/api/config",
    ),
  consent: () => request<{ text: string; approved: boolean }>("/api/study/consent"),
  screeningCriteria: () => request<ScreeningInfo>("/api/study/screening-criteria"),
  screening: (study: StudyKind, answers: Record<string, boolean>) =>
    request<{ eligible: boolean; failed_criteria: string[] }>("/api/study/screening", json("POST", { study, answers })),
  createSession: (body: {
    participant_id?: string;
    study?: StudyKind;
    condition?: "treatment" | "control";
    session_index?: number;
    allow_cloud: boolean;
    consents?: { background: boolean; fairness_audit: boolean };
    screening?: { eligible: boolean; failed_criteria: string[] };
  }) => request<{ session_id: string }>("/api/sessions", json("POST", body)),
  submitBackground: (sid: string, answers: Record<string, string | number>) =>
    request<{ saved: boolean }>(`/api/sessions/${sid}/background`, json("POST", answers)),
  uploadResume: (sid: string, file: File) => {
    const form = new FormData();
    form.append("file", file);
    return request<ParsedResume>(`/api/sessions/${sid}/resume`, { method: "POST", body: form });
  },
  submitJD: (sid: string, jd_text: string, job_title?: string) =>
    request<{ K: number }>(`/api/sessions/${sid}/jd`, json("POST", { jd_text, job_title: job_title || null })),
  analyze: (sid: string) => request<{ match: MatchResult; ats: ATSResult }>(`/api/sessions/${sid}/analyze`, json("POST")),
  startInterview: (sid: string) => request<StartResponse>(`/api/sessions/${sid}/interview/start`, json("POST")),
  answer: (sid: string, question_id: string, answer: string) =>
    request<AnswerResponse>(`/api/sessions/${sid}/interview/answer`, json("POST", { question_id, answer })),
  endInterview: (sid: string) => request<{ terminated: boolean }>(`/api/sessions/${sid}/interview/end`, json("POST")),
  report: (sid: string) => request<SessionReport>(`/api/sessions/${sid}/report`),
  submitSUS: (sid: string, responses: number[]) =>
    request<{ sus_score: number }>(`/api/sessions/${sid}/sus`, json("POST", { responses })),
  deleteSession: (sid: string) => request<{ deleted: boolean }>(`/api/sessions/${sid}`, { method: "DELETE" }),
  withdrawalRequest: (sid: string) =>
    request<{ recorded: boolean; participant_id: string; date: string; analysis_lock_date: string | null }>(
      `/api/sessions/${sid}/withdrawal-request`,
      json("POST"),
    ),
};

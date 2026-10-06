import type { ReactNode } from "react";
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { vi } from "vitest";
import Home from "../pages/Home";
import Analysis from "../pages/Analysis";
import { StudyGate, StudyProvider } from "../components/Study";
import { syntheticATS, syntheticMatch } from "./synthetic_fixtures";

function mockFetch(routes: Record<string, unknown>) {
  const fn = vi.fn(async (url: string, _init?: RequestInit) => {
    const key = Object.keys(routes).find((k) => url.endsWith(k));
    if (!key) return new Response(JSON.stringify({ detail: "not mocked" }), { status: 404 });
    return new Response(JSON.stringify(routes[key]), { status: 200 });
  });
  vi.stubGlobal("fetch", fn);
  return fn;
}

afterEach(() => vi.unstubAllGlobals());

const wrap = (ui: ReactNode, study = false, path = "/") => (
  <StudyProvider enabled={study}>
    <MemoryRouter initialEntries={[path]}>
      <StudyGate>
        <Routes>
          <Route path="/" element={ui} />
          <Route path="/analysis/:sid" element={<Analysis />} />
        </Routes>
      </StudyGate>
    </MemoryRouter>
  </StudyProvider>
);

describe("Home", () => {
  it("is local by default and warns when the cloud model is enabled", async () => {
    mockFetch({ "/api/config": { cloud_available: true, study: { consent_approved: false } } });
    render(wrap(<Home />));
    const toggle = screen.getByTestId("cloud-toggle");
    expect(screen.getByLabelText(/Run locally/)).toBeChecked();
    await waitFor(() => expect(toggle).not.toBeDisabled());
    expect(screen.queryByTestId("cloud-warning")).toBeNull();
    fireEvent.click(toggle);
    expect(screen.getByTestId("cloud-warning")).toHaveTextContent("sent to OpenAI");
  });
  it("disables the cloud option when the server has no key", async () => {
    const f = mockFetch({ "/api/config": { cloud_available: false, study: { consent_approved: false } } });
    render(wrap(<Home />));
    await waitFor(() => expect(f).toHaveBeenCalled());
    expect(screen.getByTestId("cloud-toggle")).toBeDisabled();
  });
});

describe("Analysis page", () => {
  it("shows an error state with retry when the API fails", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify({ detail: "session not found" }), { status: 404 })));
    render(wrap(<div />, false, "/analysis/abc"));
    expect(await screen.findByRole("alert")).toHaveTextContent("session not found");
    expect(screen.getByText("Try again")).toBeInTheDocument();
  });
  it("renders backend scores exactly", async () => {
    mockFetch({
      "/report": {
        session_id: "abc",
        resume: { lines: [], sections: [], entities: [], warnings: [] },
        match: syntheticMatch,
        ats: syntheticATS(),
        interview: null,
        feedback: [],
        timings: [],
      },
    });
    render(wrap(<div />, false, "/analysis/abc"));
    expect(await screen.findByTestId("score-A")).toHaveTextContent(/^68\.51824875773133$/);
    expect(screen.getByTestId("gap-1")).toHaveTextContent("0.27654321");
  });
});

describe("Study mode", () => {
  const CRITERIA = {
    criteria: [
      { id: "IN1", kind: "inclusion", studies: ["interview", "resume"], text: "Synthetic inclusion statement." },
      { id: "IN6", kind: "inclusion", studies: ["interview"], text: "Synthetic interview-only statement." },
      { id: "EX1", kind: "exclusion", studies: ["interview", "resume"], text: "Synthetic exclusion statement." },
    ],
    background_fields: { age_band: ["18-21", "22-25", "prefer_not_to_say"], english_proficiency: [1, 2, 3, 4, 5, "prefer_not_to_say"] },
  };

  async function toScreening(study: "interview" | "resume" = "interview") {
    fireEvent.change(await screen.findByLabelText("Participant ID"), { target: { value: "P07" } });
    if (study === "resume") fireEvent.change(screen.getByDisplayValue("interview study"), { target: { value: "resume" } });
    fireEvent.click(screen.getByText(/Next: eligibility check/));
    return screen.findByTestId("screening");
  }

  function answer(legend: string, value: "Yes" | "No") {
    const fs = screen.getByText(legend).closest("fieldset")!;
    fireEvent.click(within(fs).getByLabelText(value));
  }

  it("screens before consent, then shows the NOT APPROVED banner and continues", async () => {
    const f = mockFetch({
      "/api/study/consent": { text: "Synthetic consent text", approved: false },
      "/api/study/screening-criteria": CRITERIA,
      "/api/study/screening": { eligible: true, failed_criteria: [] },
    });
    render(wrap(<p>flow</p>, true));
    expect(screen.queryByTestId("consent-text")).toBeNull(); // no consent before screening
    await toScreening();
    const check = screen.getByText("Check eligibility");
    expect(check).toBeDisabled(); // every criterion must be answered
    answer("Synthetic inclusion statement.", "Yes");
    answer("Synthetic interview-only statement.", "Yes");
    answer("Synthetic exclusion statement.", "No");
    fireEvent.click(check);
    expect(await screen.findByTestId("not-approved")).toBeInTheDocument();
    expect(screen.getByTestId("consent-text")).toHaveTextContent("Synthetic consent text");
    const body = JSON.parse(f.mock.calls.find((c) => String(c[0]).endsWith("/api/study/screening"))![1]!.body as string);
    expect(body).toEqual({ study: "interview", answers: { IN1: true, IN6: true, EX1: false } });
    fireEvent.click(screen.getByText("I agree and want to take part"));
    expect(screen.getByText("flow")).toBeInTheDocument(); // no background consent -> straight to the app
  });

  it("blocks enrolment when a criterion fails and hides interview-only criteria for the resume study", async () => {
    mockFetch({
      "/api/study/consent": { text: "c", approved: true },
      "/api/study/screening-criteria": CRITERIA,
      "/api/study/screening": { eligible: false, failed_criteria: ["EX1"] },
    });
    render(wrap(<p>flow</p>, true));
    await toScreening("resume");
    expect(screen.queryByText("Synthetic interview-only statement.")).toBeNull();
    answer("Synthetic inclusion statement.", "Yes");
    answer("Synthetic exclusion statement.", "Yes");
    fireEvent.click(screen.getByText("Check eligibility"));
    expect(await screen.findByTestId("ineligible")).toHaveTextContent("not eligible");
    expect(screen.queryByText("flow")).toBeNull();
    expect(screen.queryByTestId("consent-text")).toBeNull();
  });

  it("shows the optional background questionnaire only after background consent", async () => {
    mockFetch({
      "/api/study/consent": { text: "c", approved: true },
      "/api/study/screening-criteria": CRITERIA,
      "/api/study/screening": { eligible: true, failed_criteria: [] },
    });
    render(wrap(<p>flow</p>, true));
    await toScreening();
    answer("Synthetic inclusion statement.", "Yes");
    answer("Synthetic interview-only statement.", "Yes");
    answer("Synthetic exclusion statement.", "No");
    fireEvent.click(screen.getByText("Check eligibility"));
    fireEvent.click(await screen.findByLabelText(/background questions/));
    fireEvent.click(screen.getByText("I agree and want to take part"));
    const form = await screen.findByTestId("background-form");
    expect(within(form).queryByRole("textbox")).toBeNull(); // no free text
    const age = within(form).getByLabelText("Age band");
    expect(Array.from((age as HTMLSelectElement).options).map((o) => o.textContent)).toEqual(
      ["(no answer)", "18-21", "22-25", "Prefer not to say"]);
    fireEvent.change(age, { target: { value: "prefer_not_to_say" } });
    fireEvent.click(within(form).getByText("Continue"));
    expect(screen.getByText("flow")).toBeInTheDocument();
  });
});

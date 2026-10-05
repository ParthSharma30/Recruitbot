import type { ReactNode } from "react";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { vi } from "vitest";
import Home from "../pages/Home";
import Analysis from "../pages/Analysis";
import { StudyGate, StudyProvider } from "../components/Study";
import { syntheticATS, syntheticMatch } from "./synthetic_fixtures";

function mockFetch(routes: Record<string, unknown>) {
  const fn = vi.fn(async (url: string) => {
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
  it("requires a participant ID and shows the NOT APPROVED banner", async () => {
    mockFetch({ "/api/study/consent": { text: "Synthetic consent text", approved: false } });
    render(wrap(<p>flow</p>, true));
    expect(await screen.findByTestId("not-approved")).toBeInTheDocument();
    expect(screen.getByTestId("consent-text")).toHaveTextContent("Synthetic consent text");
    const agree = screen.getByText(/I agree/);
    expect(agree).toBeDisabled();
    fireEvent.change(screen.getByLabelText("Participant ID"), { target: { value: "P07" } });
    fireEvent.click(agree);
    expect(screen.getByText("flow")).toBeInTheDocument();
  });
});

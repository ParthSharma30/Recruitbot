import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { vi } from "vitest";
import { StudyProvider } from "../components/Study";
import Report from "../pages/Report";
import { syntheticATS, syntheticMatch } from "./synthetic_fixtures";

afterEach(() => vi.unstubAllGlobals());

function renderReport(participantId: string | null, confirmAnswer: boolean, lockDate: string | null = "2027-03-31") {
  const report = {
    session_id: "abc", created_at: "2026-10-06T00:00:00+00:00", participant_id: participantId, condition: null,
    session_index: null, allow_cloud: false, provider: "ollama",
    resume: { lines: [], sections: [], entities: [], warnings: [] }, match: syntheticMatch, ats: syntheticATS(),
    interview: null, feedback: [], sus: null, timings: [],
  };
  const fetchMock = vi.fn(async (url: string, init?: RequestInit) => {
    if (url.endsWith("/api/config")) {
      return new Response(JSON.stringify({ cloud_available: false, study: { consent_approved: false, analysis_lock_date: lockDate } }));
    }
    if (url.endsWith("/withdrawal-request") && init?.method === "POST") {
      return new Response(JSON.stringify({ recorded: true, participant_id: participantId, date: "2026-10-06", analysis_lock_date: lockDate }));
    }
    if (url.endsWith("/api/sessions/abc") && init?.method === "DELETE") {
      return new Response(JSON.stringify({ deleted: true }));
    }
    return new Response(JSON.stringify(report));
  });
  vi.stubGlobal("fetch", fetchMock);
  const confirm = vi.fn(() => confirmAnswer);
  vi.stubGlobal("confirm", confirm);
  render(
    <StudyProvider enabled={participantId !== null}>
      <MemoryRouter initialEntries={["/report/abc"]}>
        <Routes>
          <Route path="/report/:sid" element={<Report />} />
          <Route path="/" element={<p>home</p>} />
        </Routes>
      </MemoryRouter>
    </StudyProvider>,
  );
  const calls = (method: string, suffix: string) =>
    fetchMock.mock.calls.filter(([u, i]) => String(u).endsWith(suffix) && (i as RequestInit | undefined)?.method === method);
  const configLoaded = () => waitFor(() => expect(fetchMock.mock.calls.some(([u]) => String(u).endsWith("/api/config"))).toBe(true));
  return { confirm, calls, configLoaded };
}

const lastMessage = (confirm: ReturnType<typeof vi.fn>) =>
  String((confirm.mock.calls[confirm.mock.calls.length - 1] as unknown[])[0]);

describe("Report: outside study mode", () => {
  it("keeps the single 'Delete my data' button", async () => {
    const { confirm, calls } = renderReport(null, true);
    fireEvent.click(await screen.findByText("Delete my data"));
    expect(screen.queryByText("Withdraw from the study")).toBeNull();
    expect(screen.queryByText("Delete this working copy")).toBeNull();
    expect(lastMessage(confirm)).toBe("Delete all data of this session from the server? This cannot be undone.");
    await waitFor(() => expect(calls("DELETE", "/api/sessions/abc")).toHaveLength(1));
  });
});

describe("Report: study mode (Phase P13.3)", () => {
  it("offers two clearly labelled choices instead of 'Delete my data'", async () => {
    renderReport("P07", false);
    expect(await screen.findByText("Delete this working copy")).toBeInTheDocument();
    expect(screen.getByText("Withdraw from the study")).toBeInTheDocument();
    expect(screen.queryByText("Delete my data")).toBeNull();
  });

  it("'Delete this working copy' has its own confirmation and says the study copy stays", async () => {
    const { confirm, calls } = renderReport("P07", true);
    fireEvent.click(await screen.findByText("Delete this working copy"));
    expect(lastMessage(confirm)).toMatch(/working copy.*copy saved for the study.*stays.*Withdraw from the study/s);
    await waitFor(() => expect(calls("DELETE", "/api/sessions/abc")).toHaveLength(1));
    expect(calls("POST", "/withdrawal-request")).toHaveLength(0);
  });

  it("'Withdraw from the study' shows the participant ID and lock date, records a request, deletes nothing", async () => {
    const { confirm, calls } = renderReport("P07", true, null);
    fireEvent.click(await screen.findByText("Withdraw from the study"));
    const msg = lastMessage(confirm);
    expect(msg).toContain("Participant ID: P07");
    expect(msg).toMatch(/research team, who will delete all your study data before the analysis lock date/);
    expect(msg).toMatch(/Nothing is deleted automatically/);
    expect(await screen.findByTestId("withdrawal-recorded")).toHaveTextContent("Withdrawal request recorded for participant P07");
    expect(calls("POST", "/withdrawal-request")).toHaveLength(1);
    expect(calls("DELETE", "/api/sessions/abc")).toHaveLength(0); // never deletes study data silently
    expect(screen.getByText("Withdraw from the study")).toBeDisabled();
  });

  it("names the lock date when it is configured", async () => {
    const { confirm, configLoaded } = renderReport("P07", false, "2027-03-31");
    const button = await screen.findByText("Withdraw from the study");
    await configLoaded();
    await waitFor(() => {
      fireEvent.click(button);
      expect(lastMessage(confirm)).toContain("before the analysis lock date (2027-03-31)");
    });
  });

  it("cancelling the withdrawal sends nothing", async () => {
    const { calls } = renderReport("P07", false);
    fireEvent.click(await screen.findByText("Withdraw from the study"));
    expect(calls("POST", "/withdrawal-request")).toHaveLength(0);
    expect(screen.queryByTestId("withdrawal-recorded")).toBeNull();
  });
});

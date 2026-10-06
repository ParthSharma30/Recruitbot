import { fireEvent, render, screen } from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { vi } from "vitest";
import { StudyProvider } from "../components/Study";
import Report from "../pages/Report";
import { syntheticATS, syntheticMatch } from "./synthetic_fixtures";

afterEach(() => vi.unstubAllGlobals());

function renderReport(participantId: string | null) {
  const report = {
    session_id: "abc", created_at: "2026-10-06T00:00:00+00:00", participant_id: participantId, condition: null,
    session_index: null, allow_cloud: false, provider: "ollama",
    resume: { lines: [], sections: [], entities: [], warnings: [] }, match: syntheticMatch, ats: syntheticATS(),
    interview: null, feedback: [], sus: null, timings: [],
  };
  vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify(report), { status: 200 })));
  const confirm = vi.fn(() => false);
  vi.stubGlobal("confirm", confirm);
  render(
    <StudyProvider enabled={false}>
      <MemoryRouter initialEntries={["/report/abc"]}>
        <Routes>
          <Route path="/report/:sid" element={<Report />} />
        </Routes>
      </MemoryRouter>
    </StudyProvider>,
  );
  return confirm;
}

describe("Report delete button", () => {
  it("says that the study copy is not deleted for study sessions (addendum 12.6)", async () => {
    const confirm = renderReport("P07");
    fireEvent.click(await screen.findByText("Delete my data"));
    expect(confirm).toHaveBeenCalledTimes(1);
    expect(String((confirm.mock.calls[0] as unknown[])[0])).toMatch(/does not delete that copy.*withdraw/s);
  });
  it("says everything is deleted for non-study sessions", async () => {
    const confirm = renderReport(null);
    fireEvent.click(await screen.findByText("Delete my data"));
    expect(String((confirm.mock.calls[0] as unknown[])[0])).toBe(
      "Delete all data of this session from the server? This cannot be undone.",
    );
  });
});

import { fireEvent, render, screen, within } from "@testing-library/react";
import { CriteriaTable, GapList, ScoresDisplay } from "../components/Scores";
import { FeedbackPanel, starParts } from "../components/Feedback";
import { highlightEntities } from "../components/Resume";
import { NotApprovedBanner } from "../components/Study";
import { Num } from "../components/common";
import { syntheticATS, syntheticAnswer, syntheticCriteria, syntheticFeedback, syntheticMatch } from "./synthetic_fixtures";

describe("ScoresDisplay renders exactly the values received", () => {
  it("shows M, A, kappa and CRI verbatim", () => {
    render(<ScoresDisplay match={syntheticMatch} ats={syntheticATS()} />);
    expect(screen.getByTestId("score-M")).toHaveTextContent(/^0\.3141553043416606$/);
    expect(screen.getByTestId("score-A")).toHaveTextContent(/^68\.51824875773133$/);
    expect(screen.getByTestId("score-kappa")).toHaveTextContent(/^0\.15384615384615385$/);
    expect(screen.getByTestId("score-CRI")).toHaveTextContent(/^0\.4811175367977043$/);
    expect(screen.getByTestId("readiness")).toHaveTextContent("not high");
  });
});

describe("Num", () => {
  it("never rounds and shows unavailable for null", () => {
    render(
      <div>
        <Num value={0.1 + 0.2} testId="a" />
        <Num value={null} testId="b" />
      </div>,
    );
    expect(screen.getByTestId("a")).toHaveTextContent(String(0.1 + 0.2));
    expect(screen.getByTestId("b")).toHaveTextContent("unavailable");
  });
});

describe("CriteriaTable", () => {
  it("lists all 18 criteria with exact x and advice only when valid", () => {
    const { rerender } = render(<CriteriaTable ats={syntheticATS(true)} />);
    for (const c of syntheticCriteria()) expect(screen.getByTestId(`x-${c.id}`)).toHaveTextContent(String(c.x));
    expect(screen.getAllByTestId(/^criterion-/)).toHaveLength(18);
    expect(screen.getByTestId("advice-F1")).toHaveTextContent("synthetic advice F1");
    expect(screen.queryByTestId("advice-L4")).toBeNull();
    rerender(<CriteriaTable ats={syntheticATS(false)} />);
    expect(screen.queryByTestId("advice-F1")).toBeNull();
    expect(screen.getByTestId("advice-invalid")).toHaveTextContent("invalid: synthetic failure");
    expect(within(screen.getByTestId("criterion-F2")).getByText("synthetic evidence F2")).toBeInTheDocument();
  });
});

describe("GapList", () => {
  it("shows WSGS, s_hat and the best resume line exactly", () => {
    render(<GapList gaps={syntheticMatch.gap_list} />);
    const gap = screen.getByTestId("gap-1");
    expect(gap).toHaveTextContent("0.27654321");
    expect(gap).toHaveTextContent("0.123456789");
    expect(gap).toHaveTextContent("synthetic bullet");
  });
  it("says so when there are no gaps", () => {
    render(<GapList gaps={[]} />);
    expect(screen.getByText(/No gaps/)).toBeInTheDocument();
  });
});

describe("FeedbackPanel", () => {
  it("renders the four dimensions, D_comp and BERTScore exactly", () => {
    render(<FeedbackPanel feedback={syntheticFeedback()} answer={syntheticAnswer} />);
    expect(screen.getByTestId("dim-D_str")).toHaveTextContent(/^8$/);
    expect(screen.getByTestId("dim-D_rel")).toHaveTextContent(/^6\.123456789$/);
    expect(screen.getByTestId("dim-D_spc")).toHaveTextContent(/^3\.3333333333333335$/);
    expect(screen.getByTestId("dim-D_con")).toHaveTextContent(/^9\.4$/);
    expect(screen.getByTestId("dim-D_comp")).toHaveTextContent(/^6\.714197530583333$/);
    expect(screen.getByTestId("bertscore")).toHaveTextContent(/^0\.8435946106910706$/);
    expect(screen.getByTestId("explanation")).toHaveTextContent("Synthetic explanation.");
    expect(screen.queryByText("Synthetic reference answer.")).toBeNull();
    fireEvent.click(screen.getByText(/Show reference answer/));
    expect(screen.getByText("Synthetic reference answer.")).toBeInTheDocument();
    const marks = screen.getByTestId("star-answer").querySelectorAll("mark");
    expect(Array.from(marks).map((m) => m.getAttribute("title"))).toEqual(["situation", "action", "result"]);
  });
  it("shows unavailable when STAR extraction failed", () => {
    render(
      <FeedbackPanel
        feedback={syntheticFeedback({ star_extraction_valid: false, SCS: null, D_str: null, D_comp: null, bertscore_f1: null })}
        answer={syntheticAnswer}
      />,
    );
    expect(screen.getByTestId("dim-D_str")).toHaveTextContent("unavailable");
    expect(screen.getByTestId("dim-D_comp")).toHaveTextContent("unavailable");
    expect(screen.getByTestId("bertscore")).toHaveTextContent("unavailable");
    expect(screen.getByText(/STAR extraction failed/)).toBeInTheDocument();
  });
});

describe("highlight helpers", () => {
  it("splits entity spans by offset", () => {
    const parts = highlightEntities("Python at Acme", 100, [
      { text: "Python", label: "SKILL", start_char: 100, end_char: 106, section: "skills", source: "entity_ruler" },
      { text: "Acme", label: "ORG", start_char: 110, end_char: 114, section: "skills", source: "spacy_ner" },
      { text: "outside", label: "ORG", start_char: 5, end_char: 12, section: "x", source: "spacy_ner" },
    ]);
    expect(parts).toEqual([{ text: "Python", label: "SKILL" }, { text: " at " }, { text: "Acme", label: "ORG" }]);
  });
  it("finds STAR spans in a whitespace-normalized answer", () => {
    expect(starParts("A  b\nc", { situation: "b c", task: "", action: "", result: "" })).toEqual([
      { text: "A " },
      { text: "b c", key: "situation" },
    ]);
  });
});

describe("NotApprovedBanner", () => {
  it("is visible until approved", () => {
    const { rerender } = render(<NotApprovedBanner approved={false} />);
    expect(screen.getByTestId("not-approved")).toHaveTextContent("NOT APPROVED");
    rerender(<NotApprovedBanner approved={true} />);
    expect(screen.queryByTestId("not-approved")).toBeNull();
  });
});

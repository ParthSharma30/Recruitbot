import { BrowserRouter, Link, Route, Routes, useLocation } from "react-router-dom";
import { StudyGate, StudyProvider, useStudy } from "./components/Study";
import Analysis from "./pages/Analysis";
import Home from "./pages/Home";
import Interview from "./pages/Interview";
import Report from "./pages/Report";

/** Keeps ?study=1 on every internal link while study mode is on. */
export function useStudyPath() {
  const { study } = useStudy();
  return (p: string) => (study.enabled ? `${p}?study=1` : p);
}

function Shell() {
  const { study } = useStudy();
  const location = useLocation();
  const sid = location.pathname.split("/")[2];
  const path = useStudyPath();
  return (
    <div className="mx-auto max-w-5xl p-4">
      <header className="flex items-baseline justify-between border-b pb-2">
        <Link to={path("/")} className="text-xl font-bold">RecruitBot</Link>
        <nav className="text-sm space-x-3">
          {sid && (
            <>
              <Link to={path(`/analysis/${sid}`)}>Analysis</Link>
              <Link to={path(`/interview/${sid}`)}>Interview</Link>
              <Link to={path(`/report/${sid}`)}>Report</Link>
            </>
          )}
          {study.enabled && <span className="rounded bg-purple-100 px-2 text-purple-800">study mode</span>}
        </nav>
      </header>
      <p className="mt-2 text-xs text-slate-500">
        Local/offline by default: processing runs on this computer unless you explicitly enable the cloud model. This tool
        offers no formal privacy guarantee.
      </p>
      <StudyGate>
        <Routes>
          <Route path="/" element={<Home />} />
          <Route path="/analysis/:sid" element={<Analysis />} />
          <Route path="/interview/:sid" element={<Interview />} />
          <Route path="/report/:sid" element={<Report />} />
        </Routes>
      </StudyGate>
      <footer className="mt-8 border-t pt-2 text-center text-xs text-slate-500" data-testid="llama-attribution">
        Built with Meta Llama 3
      </footer>
    </div>
  );
}

export default function App() {
  const studyEnabled = new URLSearchParams(window.location.search).get("study") === "1";
  return (
    <StudyProvider enabled={studyEnabled}>
      <BrowserRouter>
        <Shell />
      </BrowserRouter>
    </StudyProvider>
  );
}

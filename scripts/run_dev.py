"""`make run`: starts the FastAPI backend (127.0.0.1:8000) and the Vite frontend (127.0.0.1:5173) together.

Both bind to localhost only. Stop with Ctrl+C. Ollama must already be running (`ollama serve`).
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    npm = shutil.which("npm")
    if npm is None:
        print("ERROR: npm not found (Node.js 20+ required)", file=sys.stderr)
        return 1
    if not (ROOT / "frontend" / "node_modules").exists():
        print("ERROR: frontend dependencies missing; run `make setup` first", file=sys.stderr)
        return 1
    backend = subprocess.Popen([sys.executable, "-m", "uvicorn", "--factory", "recruitbot.api.app:app_factory",
                                "--host", "127.0.0.1", "--port", "8000"], cwd=ROOT)
    frontend = subprocess.Popen([npm, "run", "dev"], cwd=ROOT / "frontend")
    print("RecruitBot: backend http://127.0.0.1:8000  frontend http://127.0.0.1:5173  (Ctrl+C to stop)")
    procs = [backend, frontend]
    try:
        while all(p.poll() is None for p in procs):
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        for p in procs:
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    p.kill()
    return max((p.returncode or 0) for p in procs)


if __name__ == "__main__":
    sys.exit(main())

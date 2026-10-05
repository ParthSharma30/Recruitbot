"""Run npm tasks for the frontend from the Makefile (shell-agnostic; works under cmd.exe and sh)."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

FRONTEND = Path(__file__).resolve().parents[1] / "frontend"

TASKS = {
    "ci": [["ci"]],
    "install": [["install"]],
    "lint": [["run", "lint"]],
    "test": [["run", "test"]],
    "build": [["run", "build"]],
    "dev": [["run", "dev"]],
}


def main() -> int:
    if len(sys.argv) != 2 or sys.argv[1] not in TASKS:
        print(f"usage: frontend_cmd.py {{{'|'.join(TASKS)}}}", file=sys.stderr)
        return 2
    if not (FRONTEND / "package.json").exists():
        print(f"ERROR: {FRONTEND / 'package.json'} not found", file=sys.stderr)
        return 1
    npm = shutil.which("npm")
    if npm is None:
        print("ERROR: npm not found on PATH (Node.js 20+ required)", file=sys.stderr)
        return 1
    for args in TASKS[sys.argv[1]]:
        rc = subprocess.call([npm, *args], cwd=FRONTEND)
        if rc != 0:
            return rc
    return 0


if __name__ == "__main__":
    sys.exit(main())

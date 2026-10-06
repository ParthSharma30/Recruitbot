"""Shared harness plumbing: real-data checks that fail loudly, synthetic-data guards, run directories and
provenance-stamped outputs (spec 1, 15)."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from recruitbot.config import REPO_ROOT, AppConfig, load_config

from .manifest import build_manifest, new_run_id, sha256_file, write_manifest

DEFAULT_DATA_DIR = REPO_ROOT / "data" / "eval"
DEFAULT_RESULTS_DIR = REPO_ROOT / "results"


class DataMissingError(SystemExit):
    """Raised (exit code 2) when the real evaluation data an analysis needs is absent or malformed."""

    def __init__(self, message: str):
        super().__init__(f"ERROR (missing evaluation data): {message}")
        self.message = message


class SyntheticDataError(SystemExit):
    def __init__(self, message: str):
        super().__init__(f"ERROR (synthetic data guard): {message}")


def _inside(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def guard_paths(data_dir: Path, results_dir: Path) -> None:
    """Synthetic fixtures may never reach results/ and analyses may never read them (spec 1.3):
    - files named synthetic_* inside the real data/eval are refused;
    - results/ may only be written when reading the real data/eval."""
    if _inside(data_dir, DEFAULT_DATA_DIR):
        bad = [p for p in data_dir.rglob("synthetic_*")]
        if bad:
            raise SyntheticDataError(f"synthetic files found in {data_dir}: {[str(b) for b in bad[:5]]}")
    elif _inside(results_dir, DEFAULT_RESULTS_DIR):
        raise SyntheticDataError(f"results/ can only be written from the real data/eval, not from {data_dir}")
    if _inside(data_dir, REPO_ROOT / "backend" / "tests") and _inside(results_dir, DEFAULT_RESULTS_DIR):
        raise SyntheticDataError("test fixtures may not be written to results/")


def require_dir(path: Path, what: str) -> Path:
    if not path.is_dir():
        raise DataMissingError(f"{what}: directory {path} does not exist (see data/eval/README.md)")
    if not any(p for p in path.iterdir() if not p.name.startswith(".")):
        raise DataMissingError(f"{what}: directory {path} is empty (see data/eval/README.md)")
    return path


def require_file(path: Path, what: str) -> Path:
    if not path.is_file():
        raise DataMissingError(f"{what}: file {path} does not exist (see data/eval/README.md)")
    if path.stat().st_size == 0:
        raise DataMissingError(f"{what}: file {path} is empty")
    return path


def read_csv(path: Path, what: str, columns: Iterable[str]) -> pd.DataFrame:
    require_file(path, what)
    df = pd.read_csv(path)
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise DataMissingError(f"{what}: {path} lacks required column(s) {missing}")
    if df.empty:
        raise DataMissingError(f"{what}: {path} has no rows")
    return df


@dataclass
class Run:
    """One harness run: owns results/{run_id}/{script}/ and the manifest."""

    run_id: str
    script: str
    cfg: AppConfig
    data_dir: Path
    results_dir: Path
    inputs: dict[str, str] = field(default_factory=dict)
    extra_models: dict[str, Any] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    @property
    def out(self) -> Path:
        d = self.results_dir / self.run_id / self.script
        d.mkdir(parents=True, exist_ok=True)
        return d

    def track(self, path: Path) -> Path:
        """Record the SHA-256 of an input file (provenance)."""
        try:
            key = path.resolve().relative_to(self.data_dir.resolve()).as_posix()
        except ValueError:
            key = str(path)
        self.inputs[key] = sha256_file(path)
        return path

    def warn(self, message: str) -> None:
        self.warnings.append(message)
        print(f"WARNING: {message}", file=sys.stderr)

    def provenance(self) -> str:
        from .manifest import git_commit

        return f"run_id={self.run_id}, commit={git_commit()}, config_hash={self.cfg.config_hash}"

    def write_json(self, name: str, obj: Any) -> Path:
        p = self.out / name
        p.write_text(json.dumps(obj, indent=2, default=_jsonable), encoding="utf-8", newline="\n")
        return p

    def write_csv(self, name: str, df: pd.DataFrame) -> Path:
        p = self.out / name
        with open(p, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(f"# {self.provenance()}\n")
            df.to_csv(fh, index=False, lineterminator="\n")
        return p

    def write_text(self, name: str, text: str) -> Path:
        p = self.out / name
        p.write_text(text, encoding="utf-8", newline="\n")
        return p

    def finish(self) -> Path:
        if self.warnings:
            self.extra["warnings"] = self.warnings
        m = build_manifest(self.run_id, self.cfg, f"eval/{self.script}.py", self.inputs, self.extra_models, self.extra)
        return write_manifest(m, self.out)


def _jsonable(obj: Any) -> Any:
    if hasattr(obj, "item"):
        return obj.item()
    if hasattr(obj, "tolist"):
        return obj.tolist()
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    return str(obj)


def read_results_csv(path: Path) -> pd.DataFrame:
    """Read a harness CSV, skipping only its first-line provenance comment (values may contain '#', e.g. 'C#')."""
    with open(path, encoding="utf-8") as fh:
        first = fh.readline()
    return pd.read_csv(path, skiprows=1 if first.startswith("# ") else 0)


def base_parser(description: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="real evaluation data (default data/eval)")
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    ap.add_argument("--run-id", default=None, help="reuse a run id (make reproduce passes one id to all scripts)")
    ap.add_argument("--config", type=Path, default=None)
    return ap


def start_run(script: str, data_dir: Path, results_dir: Path, run_id: str | None = None,
              config: Path | None = None, cfg: AppConfig | None = None) -> Run:
    guard_paths(Path(data_dir), Path(results_dir))
    return Run(run_id=run_id or new_run_id(), script=script, cfg=cfg or load_config(config),
               data_dir=Path(data_dir), results_dir=Path(results_dir))


def cli(main: Callable[..., Any], description: str, extra_args: Callable[[argparse.ArgumentParser], None] | None = None):
    ap = base_parser(description)
    if extra_args:
        extra_args(ap)
    args = vars(ap.parse_args())
    result = main(**args)
    print(f"done: results written to {result}")
    return result


NOT_RUN_FILE = "NOT_RUN.yaml"


def load_not_run(data_dir: Path, known_steps: set[str] | None = None) -> dict[str, str]:
    """Phase P14: ``{data_dir}/NOT_RUN.yaml`` maps pipeline steps that are deliberately not run to the reason (e.g.
    "requires human participants"). Every listed step must have a non-empty reason (and, if ``known_steps`` is given,
    be one of them). Steps that are not listed still fail loudly when their data are missing."""
    path = Path(data_dir) / NOT_RUN_FILE
    if not path.is_file():
        return {}
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise DataMissingError(f"{path}: expected a mapping 'step: reason'")
    if known_steps is not None and (unknown := sorted(set(raw) - known_steps)):
        raise DataMissingError(f"{path}: unknown pipeline step(s) {unknown}; known: {sorted(known_steps)}")
    if not_ok := [k for k, v in raw.items() if not isinstance(v, str) or not v.strip()]:
        raise DataMissingError(f"{path}: a reason is required for {not_ok}")
    return {str(k): v.strip() for k, v in raw.items()}

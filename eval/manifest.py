"""Run manifests (spec 1.5, 15): every harness run writes results/{run_id}/manifest.json with the git commit,
config hash, package versions, model identifiers (incl. the Ollama digest), decoding params, seeds, hardware
and SHA-256 hashes of every input file."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import uuid
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

from recruitbot.config import REPO_ROOT, AppConfig
from recruitbot.schemas import RunManifest

PACKAGES = ["fastapi", "pydantic", "spacy", "spacy-transformers", "en-core-web-trf", "sentence-transformers",
            "transformers", "torch", "langchain", "langchain-community", "langchain-openai", "faiss-cpu",
            "pdfplumber", "python-docx", "bert-score", "scikit-learn", "scipy", "statsmodels", "pingouin",
            "rank-bm25", "textstat", "pandas", "numpy", "matplotlib", "krippendorff", "httpx"]


def new_run_id() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit() -> str:
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True,
                                         stderr=subprocess.DEVNULL).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO_ROOT,
                                        text=True, stderr=subprocess.DEVNULL).strip()
        return commit + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown (not a git checkout)"


def package_versions() -> dict[str, str]:
    out = {}
    for p in PACKAGES:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            out[p] = "not installed"
    return out


def hardware() -> dict[str, Any]:
    info: dict[str, Any] = {"os": platform.platform(), "machine": platform.machine(),
                            "processor": platform.processor(), "cpu_count": os.cpu_count(),
                            "python": platform.python_version()}
    try:
        import psutil  # optional

        info["ram_gb"] = round(psutil.virtual_memory().total / 1e9, 2)
    except ImportError:
        if platform.system() == "Windows":
            try:
                import ctypes

                class _MS(ctypes.Structure):
                    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                                ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]

                ms = _MS()
                ms.dwLength = ctypes.sizeof(_MS)
                ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
                info["ram_gb"] = round(ms.ullTotalPhys / 1e9, 2)
            except Exception:  # pragma: no cover - platform specific
                info["ram_gb"] = "unknown"
        elif hasattr(os, "sysconf"):
            try:
                info["ram_gb"] = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, 2)
            except (ValueError, OSError):
                info["ram_gb"] = "unknown"
    try:
        gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                                      text=True, stderr=subprocess.DEVNULL, timeout=10).strip()
        info["gpu"] = gpu or "none"
    except (OSError, subprocess.SubprocessError):
        info["gpu"] = "none detected"
    try:
        import torch

        info["torch_device"] = "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:  # pragma: no cover
        pass
    return info


def model_identifiers(cfg: AppConfig, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    ids: dict[str, Any] = {"spacy_model": cfg.parser.spacy_model,
                           "embedding_model": cfg.matcher.embedding_model,
                           "bertscore": cfg.feedback.bertscore.model_dump(),
                           "llm_local": cfg.llm.ollama_model,
                           "llm_cloud": cfg.llm.openai_model}
    try:
        ids["spacy_model_version"] = metadata.version("en-core-web-trf")
    except metadata.PackageNotFoundError:
        ids["spacy_model_version"] = "not installed"
    try:
        from recruitbot.llm.ollama import OllamaProvider

        ids["ollama_digest"] = OllamaProvider(cfg.llm.ollama_base_url, cfg.llm.ollama_model, cfg.llm.seed,
                                              cfg.llm.num_ctx, 5).model_digest()
    except Exception:  # pragma: no cover - Ollama optional for non-LLM runs
        ids["ollama_digest"] = None
    if extra:
        ids.update(extra)
    return ids


def build_manifest(run_id: str, cfg: AppConfig, script: str, input_files: dict[str, str],
                   extra_models: dict[str, Any] | None = None, extra: dict[str, Any] | None = None) -> RunManifest:
    return RunManifest(
        run_id=run_id, git_commit=git_commit(), config_hash=cfg.config_hash, config_path=cfg.source_path,
        package_versions=package_versions(), model_identifiers=model_identifiers(cfg, extra_models),
        decoding_params={"temperature_scoring": cfg.llm.temperature_scoring,
                         "temperature_generation": cfg.llm.temperature_generation, "num_ctx": cfg.llm.num_ctx,
                         "json_retry_attempts": cfg.llm.json_retry_attempts},
        seeds={"global_seed": cfg.reproducibility.global_seed, "llm_seed": cfg.llm.seed},
        hardware=hardware(), input_file_hashes=dict(sorted(input_files.items())),
        timestamp=datetime.now(UTC).isoformat(), script=script, extra=extra or {})


def write_manifest(manifest: RunManifest, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "manifest.json"
    path.write_text(json.dumps(manifest.model_dump(), indent=2), encoding="utf-8", newline="\n")
    return path

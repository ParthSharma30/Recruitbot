"""Machine readiness check (spec Section 2).

Prints PASS/FAIL for: the Python version, every pinned package version, the spaCy model,
Ollama reachability, and whether the pinned Llama model has been pulled (with its digest).
Exit code 0 only if every check passes.
"""

from __future__ import annotations

import json
import os
import platform
import sys
import urllib.error
import urllib.request
from importlib import metadata
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]

# (distribution name, required version prefix or exact version, how to compare)
EXPECTED_PACKAGES: list[tuple[str, str]] = [
    ("fastapi", "0.111."),
    ("uvicorn", ""),
    ("pydantic", "2."),
    ("spacy", "3.7."),
    ("spacy-transformers", "1.3."),
    ("en-core-web-trf", "3.7."),
    ("sentence-transformers", "3.0."),
    ("transformers", "4.41."),
    ("torch", "2.3.1"),
    ("langchain", "0.2."),
    ("langchain-community", "0.2."),
    ("langchain-openai", "0.1."),
    ("faiss-cpu", "1.7.4"),
    ("pdfplumber", ""),
    ("python-docx", ""),
    ("bert-score", ""),
    ("scikit-learn", ""),
    ("scipy", ""),
    ("statsmodels", ""),
    ("pingouin", ""),
    ("rank-bm25", ""),
    ("textstat", ""),
    ("pandas", ""),
    ("numpy", "1."),
    ("matplotlib", ""),
    ("pytest", ""),
    ("hypothesis", ""),
    ("pytest-cov", ""),
]


def _line(ok: bool, name: str, detail: str) -> bool:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    return ok


def check_python() -> bool:
    v = sys.version_info
    return _line(v.major == 3 and v.minor == 11, "python", platform.python_version() + " (required 3.11.x)")


def check_packages() -> bool:
    all_ok = True
    for dist, prefix in EXPECTED_PACKAGES:
        try:
            version = metadata.version(dist)
        except metadata.PackageNotFoundError:
            all_ok &= _line(False, dist, "not installed")
            continue
        ok = version.startswith(prefix) if prefix else True
        want = f"required {prefix}*" if prefix else "any"
        all_ok &= _line(ok, dist, f"{version} ({want})")
    try:
        import torch

        all_ok &= _line(not torch.cuda.is_available() or "+cpu" in torch.__version__,
                        "torch build", f"{torch.__version__} (CPU build expected)")
    except Exception as exc:  # pragma: no cover - reported, not hidden
        all_ok &= _line(False, "torch build", f"import failed: {exc}")
    return all_ok


def check_spacy_model(model_name: str) -> bool:
    try:
        import spacy

        nlp = spacy.load(model_name)
        return _line(True, "spaCy model", f"{model_name} {nlp.meta.get('version')} pipes={nlp.pipe_names}")
    except Exception as exc:
        return _line(False, "spaCy model", f"{model_name} could not be loaded: {exc}")


def _get_json(url: str, timeout: float = 5.0) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as resp:  # noqa: S310 - local URL from config
        return json.loads(resp.read().decode("utf-8"))


def check_ollama(base_url: str, model: str) -> bool:
    try:
        version = _get_json(f"{base_url}/api/version")
        ok = _line(True, "ollama reachable", f"{base_url} version={version.get('version')}")
    except (urllib.error.URLError, OSError, ValueError) as exc:
        _line(False, "ollama reachable", f"{base_url}: {exc}")
        return _line(False, "llama model pulled", f"{model}: cannot check, Ollama unreachable")
    tags = _get_json(f"{base_url}/api/tags")
    found = [m for m in tags.get("models", []) if m.get("name") == model or m.get("model") == model]
    if found:
        ok &= _line(True, "llama model pulled", f"{model} digest={found[0].get('digest')}")
    else:
        ok &= _line(False, "llama model pulled", f"{model} not found; run `ollama pull {model}`")
    return ok


def main() -> int:
    cfg_path = Path(os.environ.get("RECRUITBOT_CONFIG") or REPO_ROOT / "config" / "default.yaml")
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    base_url = (os.environ.get("OLLAMA_BASE_URL") or cfg["llm"]["ollama_base_url"]).rstrip("/")
    results = [
        check_python(),
        check_packages(),
        check_spacy_model(cfg["parser"]["spacy_model"]),
        check_ollama(base_url, cfg["llm"]["ollama_model"]),
    ]
    ok = all(results)
    print("\nENVIRONMENT READY" if ok else "\nENVIRONMENT NOT READY (see FAIL lines above)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

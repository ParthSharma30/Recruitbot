"""Generates THIRD_PARTY_NOTICES.md (addendum 12.5) from LOCAL metadata only — never from assumptions:
- Python packages: installed distribution metadata (License-Expression / License / Trove classifiers)
- Hugging Face models: the model card (README.md front matter) in the local cache at the pinned snapshot
- spaCy model: meta.json of the installed package
- Llama 3: the licence text served by the local Ollama for the pinned tag (checked for the Meta licence title)
- Frontend packages: node_modules/<pkg>/package.json
Anything that cannot be verified offline is written as "to verify" and listed at the end.

    uv run python scripts/third_party_notices.py
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from importlib import metadata
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "THIRD_PARTY_NOTICES.md"
LLAMA_LICENSE_COPY = ROOT / "licenses" / "META_LLAMA_3_COMMUNITY_LICENSE.txt"

PY_PACKAGES = ["fastapi", "uvicorn", "pydantic", "spacy", "spacy-transformers", "thinc", "sentence-transformers",
               "transformers", "tokenizers", "huggingface-hub", "torch", "numpy", "scipy", "scikit-learn", "pandas",
               "statsmodels", "pingouin", "krippendorff", "rank-bm25", "textstat", "matplotlib", "langchain",
               "langchain-core", "langchain-community", "langchain-openai", "openai", "faiss-cpu", "pdfplumber",
               "pdfminer.six", "python-docx", "bert-score", "reportlab", "jinja2", "pyyaml", "httpx",
               "python-multipart", "pytest", "hypothesis", "detect-secrets", "ruff"]
HF_MODELS = {"sentence-transformers/all-mpnet-base-v2": "e8c3b32edf5434bc2275fc9bab85f82640a19130",  # pragma: allowlist secret (public model revision, not a secret)
             "roberta-large": "722cf37b1afa9454edce342e7895e588b6ff1d59",  # pragma: allowlist secret (public model revision, not a secret)
             "intfloat/e5-base-v2": "f52bf8ec8c7124536f0efb74aca902b2995e5bcd",  # pragma: allowlist secret (public model revision, not a secret)
             "BAAI/bge-base-en-v1.5": "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a"}  # pragma: allowlist secret (public model revision, not a secret)
LLAMA_TAG = "llama3:8b-instruct-q4_K_M"
LLAMA_DIGEST = "9b8f3f3385bff4774daf0f2689af7563cc9cd7f9571ffa8aafbc2cc53ff3cb86"  # pragma: allowlist secret (public model revision, not a secret)
NPM_PACKAGES = ["react", "react-dom", "react-router-dom", "vite", "@vitejs/plugin-react", "typescript", "tailwindcss",
                "postcss", "autoprefixer", "vitest", "@testing-library/react", "@testing-library/jest-dom",
                "@testing-library/user-event", "jsdom"]
SPDX_URL = "https://spdx.org/licenses/{}.html"
LICENSE_URLS = {
    "MIT": SPDX_URL.format("MIT"), "Apache-2.0": SPDX_URL.format("Apache-2.0"),
    "BSD-3-Clause": SPDX_URL.format("BSD-3-Clause"), "BSD-2-Clause": SPDX_URL.format("BSD-2-Clause"),
    "BSD": "BSD-style; the exact text is in the package's LICENSE file", "PSF-2.0": SPDX_URL.format("PSF-2.0"),
    "MPL-2.0": SPDX_URL.format("MPL-2.0"), "ISC": SPDX_URL.format("ISC"),
    "Meta Llama 3 Community License": "https://llama.meta.com/llama3/license/",
}
CLASSIFIER_MAP = {"MIT License": "MIT", "Apache Software License": "Apache-2.0", "BSD License": "BSD",
                  "Python Software Foundation License": "PSF-2.0",
                  "Mozilla Public License 2.0 (MPL 2.0)": "MPL-2.0", "ISC License (ISCL)": "ISC"}
_SPDX_NORMALIZE = {"apache 2.0": "Apache-2.0", "apache-2.0": "Apache-2.0", "apache2.0": "Apache-2.0", "apache license 2.0": "Apache-2.0",
                   "apache software license": "Apache-2.0", "mit": "MIT", "mit license": "MIT",
                   "bsd-3-clause": "BSD-3-Clause", "bsd 3-clause": "BSD-3-Clause", "bsd-2-clause": "BSD-2-Clause",
                   "bsd": "BSD", "isc": "ISC", "mpl-2.0": "MPL-2.0"}


def normalize(lic: str) -> str:
    key = lic.strip().lower()
    return _SPDX_NORMALIZE.get(key, lic.strip())


def py_license(dist: str) -> tuple[str, str, str]:
    try:
        md = metadata.metadata(dist)
        version = metadata.version(dist)
    except metadata.PackageNotFoundError:
        return "not installed", "to verify", "package not installed"
    expr = md.get("License-Expression")
    if expr:
        return version, normalize(expr), "License-Expression metadata"
    classifiers = [c.split(" :: ")[-1] for c in md.get_all("Classifier") or [] if c.startswith("License :: OSI Approved")]
    mapped = sorted({CLASSIFIER_MAP.get(c, c) for c in classifiers})
    raw = (md.get("License") or "").strip()
    if mapped:
        return version, " / ".join(mapped), "Trove classifier metadata"
    if raw and len(raw) < 60 and "\n" not in raw:
        return version, normalize(raw), "License metadata field"
    if raw:
        first = raw.splitlines()[0][:80]
        return version, "to verify", f"License field holds a full text starting '{first}'"
    return version, "to verify", "no licence metadata"


def hf_license(repo: str, rev: str) -> tuple[str, str]:
    cache = Path.home() / ".cache" / "huggingface" / "hub" / ("models--" + repo.replace("/", "--")) / "snapshots" / rev
    card = cache / "README.md"
    if not card.is_file():
        return "to verify", f"model card not in local cache at {rev[:10]}"
    text = card.read_text(encoding="utf-8", errors="replace")
    m = re.match(r"^---\s*\n(.*?)\n---", text, re.S)
    if not m:
        return "to verify", "model card has no front matter"
    lic = (yaml.safe_load(m.group(1)) or {}).get("license")
    return (normalize(str(lic)), f"model card front matter at {rev[:10]}") if lic else ("to verify", "no license key")


def spacy_model_license() -> tuple[str, str, str]:
    try:
        import en_core_web_trf

        meta = json.loads((Path(en_core_web_trf.__file__).parent / "meta.json").read_text(encoding="utf-8"))
        return meta.get("version", "?"), normalize(meta.get("license", "to verify")), "installed meta.json"
    except Exception as exc:  # pragma: no cover - reported, not hidden
        return "?", "to verify", f"meta.json not readable: {exc}"


def llama_license() -> tuple[str, str]:
    try:
        out = subprocess.run(["ollama", "show", LLAMA_TAG, "--license"], capture_output=True, text=True,
                             encoding="utf-8", timeout=60).stdout
    except (OSError, subprocess.SubprocessError) as exc:
        return "to verify", f"ollama not available: {exc}"
    text = "\n".join(line for line in out.splitlines() if not line.startswith("time="))
    if "META LLAMA 3 COMMUNITY LICENSE AGREEMENT" not in text.upper():
        return "to verify", "licence text from Ollama does not name the Meta Llama 3 Community License"
    LLAMA_LICENSE_COPY.parent.mkdir(parents=True, exist_ok=True)
    LLAMA_LICENSE_COPY.write_text(text.strip() + "\n", encoding="utf-8", newline="\n")
    ok = "Built with Meta Llama 3" in text
    return "Meta Llama 3 Community License", ("licence text served by Ollama for the pinned tag" +
                                              ("; attribution wording 'Built with Meta Llama 3' confirmed" if ok else
                                               "; attribution wording NOT found"))


def npm_license(pkg: str) -> tuple[str, str, str]:
    pj = ROOT / "frontend" / "node_modules" / pkg / "package.json"
    if not pj.is_file():
        return "?", "to verify", "not installed in frontend/node_modules"
    data = json.loads(pj.read_text(encoding="utf-8"))
    lic = data.get("license")
    if isinstance(lic, dict):
        lic = lic.get("type")
    return data.get("version", "?"), normalize(lic) if lic else "to verify", "node_modules package.json"


def link(lic: str) -> str:
    return LICENSE_URLS.get(lic, SPDX_URL.format(lic) if re.fullmatch(r"[A-Za-z0-9.\-+]+", lic or "") else "—")


def main() -> int:
    rows_models, rows_py, rows_npm, to_verify = [], [], [], []
    lic, src = llama_license()
    rows_models.append(("Llama 3 8B Instruct (Ollama)", f"`{LLAMA_TAG}` digest `{LLAMA_DIGEST[:16]}…`", lic, src))
    for repo, rev in HF_MODELS.items():
        lic, src = hf_license(repo, rev)
        rows_models.append((repo, f"revision `{rev[:12]}`", lic, src))
    ver, lic, src = spacy_model_license()
    rows_models.append(("spaCy en_core_web_trf", ver, lic, src))
    rows_models.append(("OpenAI gpt-4o-2024-08-06 (optional cloud API, not distributed)", "API", "OpenAI terms of use",
                        "service terms, not a software licence"))
    for dist in PY_PACKAGES:
        ver, lic, src = py_license(dist)
        rows_py.append((dist, ver, lic, src))
    for pkg in NPM_PACKAGES:
        ver, lic, src = npm_license(pkg)
        rows_npm.append((pkg, ver, lic, src))
    for name, _ver, lic, src in rows_models + rows_py + rows_npm:
        if lic == "to verify":
            to_verify.append((name, src))

    def table(rows):
        lines = ["| Component | Version / revision | Licence | Licence text | Verified from |", "|---|---|---|---|---|"]
        lines += [f"| {n} | {v} | {lic} | {link(lic) if lic != 'to verify' else '—'} | {s} |" for n, v, lic, s in rows]
        return "\n".join(lines)

    text = f"""# Third-party notices

RecruitBot's own code is licensed under the Apache License 2.0 (see `LICENSE`). It uses the third-party models and
packages below, which keep their own licences. Every licence here was read from local metadata at the pinned version
or revision by `scripts/third_party_notices.py` (re-run it after any dependency change); entries that could not be
verified offline are marked **to verify**.

**Built with Meta Llama 3.** Meta Llama 3 is licensed under the Meta Llama 3 Community License, Copyright © Meta
Platforms, Inc. All Rights Reserved. RecruitBot does not redistribute the Llama 3 weights; users obtain them through
Ollama under that licence. A copy of the licence text, as served by Ollama for the pinned tag, is in
`licenses/META_LLAMA_3_COMMUNITY_LICENSE.txt`; use must also follow Meta's Llama 3 Acceptable Use Policy.

## Models

{table(rows_models)}

## Python packages (runtime and development)

{table(rows_py)}

## Frontend packages

{table(rows_npm)}

## Licence compatibility note

The evaluation harness (`eval/`) imports two packages under copyleft licences: **pingouin** (GPL-3.0) and
**krippendorff** (GPL-3.0-or-later). They are not used by the RecruitBot application (`backend/recruitbot`) and are
not redistributed with the source; users install them from PyPI. Whether releasing the Apache-2.0 harness alongside
GPL-licensed dependencies meets the project's goals must be decided by the authors (see PROGRESS.md open questions).

## To verify

{chr(10).join(f"- {n}: {s}" for n, s in to_verify) if to_verify else "Nothing — every entry above was verified from local metadata."}
"""
    OUT.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {OUT} ({len(rows_models)} models, {len(rows_py)} Python, {len(rows_npm)} npm; {len(to_verify)} to verify)")
    for n, s in to_verify:
        print(f"  to verify: {n} — {s}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

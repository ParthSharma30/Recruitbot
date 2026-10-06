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
               "statsmodels", "rank-bm25", "textstat", "matplotlib", "langchain",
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


# Packages whose metadata lists a copyleft licence among several, checked by hand: the licence text offers a choice,
# and RecruitBot uses the permissive option. Anything else that mentions GPL is reported as copyleft.
VERIFIED_CHOICE = {
    "pyphen": "LICENSE file: 'Pyphen is released under the GPL 2.0+/LGPL 2.1+/MPL 1.1 tri-license' -> used under "
              "MPL 1.1; the only dictionary RecruitBot uses (hyph_en_US.dic, via textstat) is 'BSD-style' "
              "(README_hyph_en_US.txt). Transitive dependency of textstat (ATS criterion L4).",
    "text-unidecode": "LICENSE.txt: 'you can redistribute it and/or modify it under the terms of either: GPL or "
                      "GPLv2+, or Artistic License' -> used under the Artistic License. Needed only by python-slugify "
                      "for the Kaggle CLI (development tool that downloads the Phase P14 public data); not used by "
                      "RecruitBot or the evaluation code.",
}

# Weak-copyleft (LGPL) components found by the scan and checked by hand. LGPL allows use from Apache-2.0 code; they are
# reported by name, never hidden. Anything strong-copyleft (GPL/AGPL without a permissive choice) must not exist.
VERIFIED_WEAK_COPYLEFT = {
    "autocommand": "LGPLv3; a copy vendored inside setuptools (MIT; setuptools/_vendor), which spaCy, thinc and textstat "
                   "require. Inside setuptools only two jaraco.text command-line helper scripts use it; RecruitBot does "
                   "not import it (checked: not in sys.modules after loading the API, the eval harness, the spaCy "
                   "pipeline and textstat).",
}

_COPYLEFT = re.compile(r"\b(?:A|L)?GPL|GNU (?:Lesser |Library |Affero )?General Public", re.IGNORECASE)
_WEAK = re.compile(r"\bLGPL|GNU (?:Lesser|Library) General Public", re.IGNORECASE)
_STRONG = re.compile(r"(?<![L])\bA?GPL|GNU (?:Affero )?General Public", re.IGNORECASE)
_PERMISSIVE_CHOICE = re.compile(r"\b(?:MIT|BSD|Apache|ISC|MPL)\b", re.IGNORECASE)


def _licence_texts_py(md) -> list[str]:
    texts = [md.get("License-Expression") or "", (md.get("License") or "").splitlines()[0] if md.get("License") else ""]
    texts += [c for c in md.get_all("Classifier") or [] if c.startswith("License ::")]
    return [t for t in texts if t]


def _site_package_dirs() -> list[Path]:
    import site
    import sysconfig

    dirs = {Path(p) for p in site.getsitepackages()} | {Path(sysconfig.get_paths()["purelib"]),
                                                        Path(sysconfig.get_paths()["platlib"])}
    return sorted(d for d in dirs if d.is_dir())


def metadata_files() -> list[Path]:
    """Every distribution metadata file under the site-packages folders, each counted once."""
    files = set()
    for root in _site_package_dirs():
        files |= {f.resolve() for f in root.rglob("*.dist-info/METADATA")}
        files |= {f.resolve() for f in root.rglob("*.egg-info/PKG-INFO")}
    return sorted(files)


def copyleft_scan() -> dict[str, list[tuple[str, str, str]]]:
    """Every Python distribution on disk in the environment's site-packages — direct, transitive **and vendored**
    (every ``*.dist-info/METADATA`` and ``*.egg-info/PKG-INFO`` file, so the result does not depend on what happens to be
    importable) — and every npm package in frontend/node_modules whose licence metadata mentions GPL/LGPL/AGPL.
    Keys: ``python`` (strong copyleft, GPL/AGPL), ``python_weak`` (LGPL only), ``python_choice`` (offered under a
    permissive licence as well), and the same for npm."""
    from email.parser import Parser

    found: dict[str, list[tuple[str, str, str]]] = {"python": [], "python_weak": [], "python_choice": [], "npm": [],
                                                    "npm_weak": [], "npm_choice": []}
    for f in metadata_files():
        try:
            md = Parser().parsestr(f.read_text(encoding="utf-8", errors="replace"), headersonly=True)
        except OSError:
            continue
        name = (md.get("Name") or "").lower()
        texts = _licence_texts_py(md)
        hits = [t for t in texts if _COPYLEFT.search(t)]
        if not name or not hits:
            continue
        where = f.parent.parent.name if f.parent.parent.name.startswith("_vendor") or "_vendor" in f.parts else ""
        label = f"{name}{' (vendored: ' + '/'.join(f.parts[-4:-2]) + ')' if where else ''}"
        version = md.get("Version") or "?"
        if name in VERIFIED_CHOICE:
            found["python_choice"].append((label, version, VERIFIED_CHOICE[name]))
        elif any(_PERMISSIVE_CHOICE.search(t) and " or " in t.lower() for t in hits):
            found["python_choice"].append((label, version, " | ".join(texts)))
        elif all(_WEAK.search(t) and not _STRONG.search(t) for t in hits):
            found["python_weak"].append((label, version, VERIFIED_WEAK_COPYLEFT.get(name, " | ".join(texts))))
        else:
            found["python"].append((label, version, " | ".join(texts)))
    nm = ROOT / "frontend" / "node_modules"
    for pj in sorted(nm.rglob("package.json")) if nm.is_dir() else []:
        try:
            data = json.loads(pj.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict) or "name" not in data or "version" not in data:
            continue
        lic = data.get("license")
        lic = lic.get("type") if isinstance(lic, dict) else lic
        if isinstance(lic, str) and _COPYLEFT.search(lic):
            choice = bool(_PERMISSIVE_CHOICE.search(lic)) and " or " in lic.lower()
            weak = bool(_WEAK.search(lic)) and not _STRONG.search(lic)
            key = "npm_choice" if choice else "npm_weak" if weak else "npm"
            found[key].append((data["name"], data["version"], lic))
    for key in found:
        found[key] = sorted(set(found[key]))
    return found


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
    scan = copyleft_scan()
    n_py_dists = len(metadata_files())
    nm = ROOT / "frontend" / "node_modules"
    n_npm = sum(1 for _ in nm.rglob("package.json")) if nm.is_dir() else 0
    only = [f"{n} {v} ({t})" for key in ("python", "npm") for n, v, t in scan[key]]
    copyleft_only = "; ".join(only) if only else "**none**"
    choice_list = "\n".join(f"  - {n} {v}: {t}" for key in ("python_choice", "npm_choice") for n, v, t in scan[key]) \
        or "  - none"
    weak_list = "\n".join(f"  - {n} {v}: {t}" for key in ("python_weak", "npm_weak") for n, v, t in scan[key]) \
        or "  - none"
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

## Copyleft check

Automatic scan of **every** Python distribution on disk in the environment — direct, transitive and vendored inside
other packages ({n_py_dists} metadata files read from site-packages, independent of what is importable) — and every npm
package under `frontend/node_modules` ({n_npm} package.json files) for GPL/LGPL/AGPL in the licence metadata. Since
Phase P13.4 RecruitBot has no GPL dependency: the former evaluation dependencies pingouin (GPL-3.0) and krippendorff
(GPL-3.0-or-later) were replaced by `eval/reliability.py`.

- Strong copyleft (GPL/AGPL) without a permissive option: {copyleft_only}
- Weak copyleft (LGPL), reported by name:
{weak_list}
- Offered under a choice that includes a permissive licence (the permissive option applies):
{choice_list}

## To verify

{chr(10).join(f"- {n}: {s}" for n, s in to_verify) if to_verify else "Nothing — every entry above was verified from local metadata."}
"""
    OUT.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {OUT} ({len(rows_models)} models, {len(rows_py)} Python, {len(rows_npm)} npm; {len(to_verify)} to verify; "
          f"strong copyleft: {len(only)}; weak copyleft: {len(scan['python_weak']) + len(scan['npm_weak'])})")
    for n, s in to_verify:
        print(f"  to verify: {n} — {s}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

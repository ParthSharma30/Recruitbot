"""Download every model RecruitBot needs into the local caches (spec Section 2).

- Hugging Face models: the embedding model, BERTScore's roberta-large, and the two matching baselines
  used by eval/matching_eval.py (e5-base-v2, bge-base-en-v1.5).
- The Ollama model tag from config/default.yaml (via `ollama pull`).
The spaCy model en_core_web_trf is installed as a pinned wheel by `uv sync` (see pyproject.toml).
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import yaml
from huggingface_hub import snapshot_download
from huggingface_hub.file_download import are_symlinks_supported

REPO_ROOT = Path(__file__).resolve().parents[1]

EVAL_BASELINE_MODELS = ["intfloat/e5-base-v2", "BAAI/bge-base-en-v1.5"]


def main() -> int:
    cfg = yaml.safe_load((REPO_ROOT / "config" / "default.yaml").read_text(encoding="utf-8"))
    hf_models = [
        cfg["matcher"]["embedding_model"],
        cfg["feedback"]["bertscore"]["model_type"],  # "roberta-large" on the HF hub
        *EVAL_BASELINE_MODELS,
    ]
    # On Windows without Developer Mode, huggingface_hub probes symlink support per repo folder and
    # parallel workers race that probe (WinError 1314); probe up front and download serially.
    are_symlinks_supported()
    for repo_id in hf_models:
        print(f"[download] {repo_id}")
        path = snapshot_download(repo_id=repo_id, max_workers=1, allow_patterns=["*.json", "*.txt", "*.safetensors",
                                                                 "*.model", "*.py", "merges.txt",
                                                                 "vocab.*", "*.md", "1_Pooling/*",
                                                                 "sentencepiece*"])
        print(f"[ok] {repo_id} -> {path}")
    ollama = shutil.which("ollama")
    if ollama is None:
        print("[FAIL] ollama binary not found on PATH; install Ollama, then rerun.", file=sys.stderr)
        return 1
    model = cfg["llm"]["ollama_model"]
    print(f"[download] ollama {model}")
    rc = subprocess.call([ollama, "pull", model])
    if rc != 0:
        print(f"[FAIL] ollama pull {model} exited with {rc}", file=sys.stderr)
        return rc
    print("[ok] all models present")
    return 0


if __name__ == "__main__":
    sys.exit(main())

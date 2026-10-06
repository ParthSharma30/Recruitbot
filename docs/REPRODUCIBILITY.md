# Reproducibility

## Environment (pinned)

Dependencies are resolved and locked with uv (`uv.lock`, committed); `make setup` runs `uv sync --frozen`.
Frontend dependencies are locked in `frontend/package-lock.json` (`npm ci`).

| Component | Version |
|---|---|
| Python | 3.11.8 (any 3.11.x; `faiss-cpu 1.7.4` has no wheels above 3.11) |
| uv | 0.9.3 |
| FastAPI / Pydantic | 0.111.1 / 2.13.5 |
| spaCy / spacy-transformers | 3.7.5 / 1.3.9 |
| en_core_web_trf | 3.7.3 (wheel URL pinned in `pyproject.toml`) |
| sentence-transformers | 3.0.1 |
| **transformers** | **4.41.2** — the newest release accepted by both spacy-transformers 1.3.x (`<4.42`) and sentence-transformers 3.0.x |
| torch | 2.3.1+cpu (official CPU wheel index) |
| langchain / langchain-community / langchain-core / langchain-openai | 0.2.17 / 0.2.19 / 0.2.43 / 0.1.25 |
| faiss-cpu | 1.7.4 |
| numpy | 1.26.4 (thinc 8.2 and faiss 1.7.4 need numpy < 2) |
| bert-score | 0.3.13 |
| scikit-learn, scipy, statsmodels, pandas | 1.9.1, 1.17.1, 0.15.0, 3.0.6 |
| ICC and Krippendorff's α | own implementation, `eval/reliability.py` (Phase P13.4; replaced pingouin 0.6.1 and krippendorff 0.8.2) |
| React / Vite / TypeScript / Tailwind / Vitest | 18.3.1 / 5.4.21 / 5.9.3 / 3.4.19 / 2.1.9 |
| Ollama | 0.12.0 |

`scripts/check_env.py` (`make check-env`) prints PASS/FAIL for each of these.

## Models

| Model | Identifier | Revision used during the build |
|---|---|---|
| Local LLM | Ollama `llama3:8b-instruct-q4_K_M` | digest `9b8f3f3385bff4774daf0f2689af7563cc9cd7f9571ffa8aafbc2cc53ff3cb86` |
| Cloud LLM (opt-in) | OpenAI `gpt-4o-2024-08-06` (dated snapshot); `system_fingerprint` logged per call | — |
| Embeddings | `sentence-transformers/all-mpnet-base-v2` (768-d, normalized) | `e8c3b32edf5434bc2275fc9bab85f82640a19130` |
| BERTScore | `roberta-large`, lang=en, layer 17, no rescaling, no idf | `722cf37b1afa9454edce342e7895e588b6ff1d59` |
| Matching baselines | `intfloat/e5-base-v2`; `BAAI/bge-base-en-v1.5` | `f52bf8ec8c7124536f0efb74aca902b2995e5bcd`; `a5beb1e3e68b9ab74eb54cfd186867f64f240e1a` |
| spaCy | `en_core_web_trf` 3.7.3 (RoBERTa-base) | wheel |

`make models` (`scripts/download_models.py`) downloads all of them. At runtime RecruitBot sets
`HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1` (unless already set), so only cached models are used. Every run
manifest records the model names, the Ollama digest and the BERTScore settings actually used.

## Seeds and decoding

| Setting | Value |
|---|---|
| LLM seed | 42 (Ollama `options.seed`, OpenAI `seed`) |
| Temperature, scoring calls (STAR extraction, ATS advice, explanations, holistic rating) | 0.0 |
| Temperature, generation calls (questions, reference answers) | 0.7 |
| Context window | 8192 |
| JSON retries | 2 |
| Global seed (bootstrap, assignment, packet shuffling) | 12345 |
| Bootstrap resamples | 10,000 |

Embedding encoding is deterministic on CPU (tested: identical arrays across runs). LLM outputs with a fixed seed
and temperature 0 are repeatable on the same hardware and Ollama version; Ollama may produce different text on
different GPUs/CPU splits, which is why the reliability study (15.6) measures run-to-run agreement instead of
assuming it, and why every LLM call (rendered prompt, prompt hash, raw response, parameters, model digest) is
logged.

## Reproducing the paper's numbers

1. Put the real study data in `data/eval/` (formats: `data/eval/README.md`).
2. `make reproduce` — runs NER, matching, resume study, interview study, LLM reliability, ablations, sensitivity,
   SUS, hypotheses, figures and LaTeX tables under one `run_id` in `results/{run_id}/`. It stops at the first
   analysis whose data is missing (exit code 2), and never writes placeholder tables.
3. Each `results/{run_id}/{script}/manifest.json` lists the git commit, config hash, package versions, model
   identifiers, decoding parameters, seeds, hardware and the SHA-256 of every input file. Every CSV starts with a
   `# run_id=…, commit=…, config_hash=…` line and every LaTeX table with `% generated from run_id=…, commit=…`.

Cloud (GPT-4o) runs in the reliability study need `--allow-cloud-eval` and `OPENAI_API_KEY`:
`uv run python -m eval.reproduce --allow-cloud-eval`.

## Platform notes

- **Windows:** GNU make is provided by MinGW: copy `mingw32-make.exe` to a folder on `PATH` as `make.exe` (done on
  the build machine as `~/.local/bin/make.exe`), or run `mingw32-make <target>`. Makefile recipes are
  shell-agnostic.
- **Hugging Face on Windows without Developer Mode:** `download_models.py` downloads serially because
  `huggingface_hub` races its own symlink probe (WinError 1314) when downloading in parallel.
- **Line endings:** `.gitattributes` enforces LF so prompt-file hashes are identical on every platform.
- **Build machine:** Windows 11 Pro, 16 logical CPUs, 15.6 GB RAM, NVIDIA RTX 3050 Laptop GPU (4 GB). PyTorch
  runs on CPU; Ollama splits Llama 3 ≈ 52 % CPU / 48 % GPU on this machine. Report latency only together with the
  hardware recorded in the manifest.

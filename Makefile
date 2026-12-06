# RecruitBot Makefile. Recipes are kept shell-agnostic (they run under sh or cmd.exe).
# On Windows, GNU make can be provided by MinGW's mingw32-make (see docs/REPRODUCIBILITY.md).

# Every table and figure of the paper from the downloaded public data (Phase P15); P14_RUN=<id> reuses a P14 run
.PHONY: paper
paper:
	uv run python -m eval.paper_all $(if $(P14_RUN),--p14-run $(P14_RUN),)

.PHONY: setup setup-python setup-frontend models check-env test test-fast test-ci coverage lint run reproduce frontend-test clean-results-check

setup: setup-python models setup-frontend
	uv run pre-commit install

setup-python:
	uv sync --frozen

models:
	uv run python scripts/download_models.py

setup-frontend:
	uv run python scripts/frontend_cmd.py ci

check-env:
	uv run python scripts/check_env.py

# Full suite: unit + property + integration (needs Ollama and cached models) + frontend component tests.
test:
	uv run pytest
	uv run python scripts/frontend_cmd.py test

# Unit tests only (no Ollama, no large models).
test-fast:
	uv run pytest -m "not ollama and not models"

# What CI runs.
test-ci:
	uv run pytest -m "not ollama and not models" --cov=backend/recruitbot --cov=eval --cov-report=term-missing

# Addendum 12.7: >= 85 % on backend/recruitbot AND on eval/, each checked separately.
coverage:
	uv run pytest --cov=backend/recruitbot --cov=eval --cov-report=html
	uv run coverage report --include="backend/recruitbot/*" --fail-under=85
	uv run coverage report --include="eval/*" --fail-under=85

lint:
	uv run ruff check backend eval scripts
	uv run python scripts/frontend_cmd.py lint

frontend-test:
	uv run python scripts/frontend_cmd.py test

run:
	uv run python scripts/run_dev.py

# Re-runs every evaluation end to end from data/eval/ (Section 15.9). Fails loudly if data is missing.
# DATA=<folder> runs on another data folder, e.g. make reproduce DATA=data/eval/public (Phase P14)
DATA ?= data/eval
reproduce:
	uv run python -m eval.reproduce --data-dir $(DATA)

#!/usr/bin/env sh
# Thin wrapper: all logic lives in download_models.py so it also runs on Windows.
set -e
cd "$(dirname "$0")/.."
uv run python scripts/download_models.py

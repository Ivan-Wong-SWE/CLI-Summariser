#!/usr/bin/bash
set -euo pipefail

# --- 1. Install uv and activate venv ---
pip install uv
uv venv --clear
uv pip install -e ".[dev]"
uv sync
source venv/Scripts/activate

# --- 2. Fix Linting ---
uv run ruff format src test
uv run black --target-version py312 src test
uv run mypy src
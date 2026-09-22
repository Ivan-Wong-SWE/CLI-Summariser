#!/usr/bin/bash
set -euo pipefail

# --- 1. Install uv and activate venv ---
pip install uv
uv venv --clear
uv pip install -e ".[dev]"
uv sync

# --- 2. Formatters (Modifies files locally) ---
uv run ruff format src test
uv run black --target-version py312 src test

# --- 3. Strict Linter & Type Checks (Fails script on errors) ---
uv run ruff check src test
uv run black --check --target-version py312 src test
uv run mypy src
#!/usr/bin/env bash
# Single source of truth for the default GGUF model. Used by the Dockerfile
# and by scripts/setup.sh.
#
# Usage: scripts/fetch_model.sh [dest_dir]
# Env overrides: MODEL_URL, MODEL_FILE (empty or unset means the default).
set -euo pipefail

DEFAULT_URL="https://huggingface.co/unsloth/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_K_M.gguf?download=true"
DEFAULT_FILE="Llama-3.2-1B-Instruct-Q4_K_M.gguf"

MODEL_URL="${MODEL_URL:-$DEFAULT_URL}"
MODEL_FILE="${MODEL_FILE:-$DEFAULT_FILE}"
DEST_DIR="${1:-models}"
dest="${DEST_DIR}/${MODEL_FILE}"

mkdir -p "$DEST_DIR"

if [ -f "$dest" ] && [ "$(head -c 4 "$dest")" = "GGUF" ]; then
    echo "Model already present at $dest, skipping download."
    exit 0
fi

tmp="${dest}.part"
# -f: fail on HTTP errors instead of saving an error page as the model.
curl -fL --retry 3 --retry-delay 2 --connect-timeout 30 -o "$tmp" "$MODEL_URL"

# Some endpoints answer 200 with an HTML error page. GGUF files start with "GGUF".
if [ "$(head -c 4 "$tmp")" != "GGUF" ]; then
    rm -f "$tmp"
    echo "ERROR: download is not a GGUF file" >&2
    exit 1
fi

mv "$tmp" "$dest"
echo "Model saved to $dest"
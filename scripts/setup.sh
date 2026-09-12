#!/usr/bin/bash
set -euo pipefail

# --- 1. Clone llama.cpp (pinned to a specific commit for reproducibility) ---
LLAMA_CPP_COMMIT="5bda51bfbc62e64193221e639f6ad4e08767d760"

if [ ! -d "llama.cpp" ]; then
    git clone https://github.com/ggml-org/llama.cpp.git
fi
git -C llama.cpp fetch origin "$LLAMA_CPP_COMMIT"
git -C llama.cpp checkout "$LLAMA_CPP_COMMIT"

# --- 2. Download model(s) ---
mkdir -p models

MODEL_URL="https://huggingface.co/unsloth/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_K_M.gguf?download=true"
MODEL_FILE="models/Llama-3.2-1B-Instruct-Q4_K_M.gguf"

if [ ! -f "$MODEL_FILE" ]; then
    curl -L "$MODEL_URL" -o "$MODEL_FILE"
else
    echo "Model already present at $MODEL_FILE, skipping download."
fi

echo "Setup complete."
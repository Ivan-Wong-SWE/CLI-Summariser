#!/usr/bin/bash
set -euo pipefail

# --- 1. Clone llama.cpp (pinned to a specific commit for reproducibility) ---
LLAMA_CPP_COMMIT="5bda51bfbc62e64193221e639f6ad4e08767d760"

if [ ! -d "llama.cpp" ]; then
    git clone https://github.com/ggml-org/llama.cpp.git
fi
git -C llama.cpp fetch origin "$LLAMA_CPP_COMMIT"
git -C llama.cpp checkout "$LLAMA_CPP_COMMIT"
# Clean any potentially broken build folder (e.g. interrupted setup script)
rm -rf llama.cpp/build

# --- 2. Download model(s) ---
mkdir -p models

MODEL_URL="https://huggingface.co/unsloth/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_K_M.gguf?download=true"
MODEL_FILE="models/Llama-3.2-1B-Instruct-Q4_K_M.gguf"

if [ ! -f "$MODEL_FILE" ]; then
    curl -L "$MODEL_URL" -o "$MODEL_FILE"
else
    echo "Model already present at $MODEL_FILE, skipping download."
fi

# --- 4. Install uv and activate venv ---
pip install uv
uv venv --clear
uv pip install -e ".[dev]"
uv sync
source venv/Scripts/activate

# --- 5. Install cmake and build llama.cpp ---
uv tool install cmake
# Disable test and examples for speed
uvx cmake -B llama.cpp/build -S llama.cpp -DCMAKE_DISABLE_PRECOMPILE_HEADERS=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF# uvx cmake --build llama.cpp/build --config Release
# Only build the llama-server, quicker build time
uvx cmake --build llama.cpp/build --target llama-server --config Release

echo "Setup complete."
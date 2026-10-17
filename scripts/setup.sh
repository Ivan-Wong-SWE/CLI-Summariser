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

# --- 5. Install cmake and build llama.cpp with CUDA support ---
uv tool install cmake
pip install ninja

# Find vcvars64.bat for the MSVC toolchain.
VCVARS_BAT=""
for edition in Community Professional BuildTools Enterprise; do
    candidate="C:/Program Files/Microsoft Visual Studio/2022/${edition}/VC/Auxiliary/Build/vcvars64.bat"
    if [ -f "$candidate" ]; then
        VCVARS_BAT="$candidate"
        break
    fi
done

if [ -z "$VCVARS_BAT" ]; then
    echo "ERROR: Visual Studio 2022 vcvars64.bat not found. CUDA build requires MSVC." >&2
    exit 1
fi

echo "Using vcvars64.bat: $VCVARS_BAT"

# Build with Ninja generator to avoid CMake 4.4 VS-generator CUDA issues.
# CL=/FS prevents PDB file contention during parallel MSVC compilation.
cmd /c "call \"$VCVARS_BAT\" >nul 2>&1 && set CL=/FS && uvx cmake -B llama.cpp/build -S llama.cpp -G Ninja -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=\"86;89\" -DCMAKE_DISABLE_PRECOMPILE_HEADERS=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DCMAKE_CUDA_COMPILER=\"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3\bin\nvcc.exe\""
cmd /c "call \"$VCVARS_BAT\" >nul 2>&1 && set CL=/FS && uvx cmake --build llama.cpp/build --target llama-server --config Release"

echo "Setup complete. CUDA build done."
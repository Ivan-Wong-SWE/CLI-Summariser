#!/usr/bin/env bash
# Local build for Windows (Git Bash) with CUDA and MSVC.
# The Linux and Docker build uses scripts/build_llama.sh instead.
#
# Overrides (optional):
#   CUDA_NVCC   path to nvcc.exe (auto-detected from CUDA_PATH / PATH)
#   CUDA_ARCH   semicolon-separated SM list or 'native' (default: native)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
if [ -z "${CUDA_NVCC:-}" ]; then
    if [ -n "${CUDA_PATH:-}" ] && [ -f "${CUDA_PATH}/bin/nvcc.exe" ]; then
        CUDA_NVCC="${CUDA_PATH}/bin/nvcc.exe"
    elif command -v nvcc >/dev/null 2>&1; then
        CUDA_NVCC="$(command -v nvcc)"
    else
        CUDA_NVCC="C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.3/bin/nvcc.exe"
    fi
fi
CUDA_ARCH="${CUDA_ARCH:-native}"

# --- 1. llama.cpp source, pinned (shared with the Docker build) ---------
LLAMA_CPP_COMMIT="$(cat "$SCRIPT_DIR/llama_commit.txt")"

if [ ! -d "llama.cpp" ]; then
    git clone https://github.com/ggml-org/llama.cpp.git
fi
git -C llama.cpp fetch origin "$LLAMA_CPP_COMMIT"
git -C llama.cpp checkout "$LLAMA_CPP_COMMIT"
# Remove a possibly broken build folder (e.g. From an interrupted run).
rm -rf llama.cpp/build

# --- 2. Model (shared with the Docker build) ----------------------------
bash "$SCRIPT_DIR/fetch_model.sh" models

# --- 3. Python environment ----------------------------------------------
# `uv sync` creates .venv and installs the project and its dev group.
# Activation is not needed: the README runs everything through `uv run`.
uv sync

# --- 4. Build tools ------------------------------------------------------
uv tool install cmake
uv tool install ninja

# --- 5. Find the MSVC toolchain -----------------------------------------
VCVARS_BAT=""
# Check for microsoft c++ to ensure cmake can work
for edition in Community Professional BuildTools Enterprise; do
    candidate="C:/Program Files/Microsoft Visual Studio/2022/${edition}/VC/Auxiliary/Build/vcvars64.bat"
    if [ -f "$candidate" ]; then
        VCVARS_BAT="$candidate"
        break
    fi
done

# Final CMAKE and CUDA install check
if [ -z "$VCVARS_BAT" ]; then
    echo "ERROR: Visual Studio 2022 vcvars64.bat not found. The CUDA build requires MSVC." >&2
    exit 1
fi
if [ ! -f "$CUDA_NVCC" ]; then
    echo "ERROR: nvcc not found at $CUDA_NVCC. Set CUDA_NVCC to override." >&2
    exit 1
fi

echo "Using vcvars64.bat: $VCVARS_BAT"
echo "Using nvcc: $CUDA_NVCC"

# --- 6. Build llama-server with CUDA ------------------------------------
# Ninja avoids CMake's Visual Studio generator CUDA issues. CL=/FS prevents
# PDB contention during parallel MSVC compilation.
cmd /c "call \"$VCVARS_BAT\" >nul 2>&1 && set CL=/FS && uvx cmake -B llama.cpp/build -S llama.cpp -G Ninja -DBUILD_SHARED_LIBS=ON -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=\"$CUDA_ARCH\" -DCMAKE_DISABLE_PRECOMPILE_HEADERS=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DCMAKE_CUDA_COMPILER=\"$CUDA_NVCC\""
cmd /c "call \"$VCVARS_BAT\" >nul 2>&1 && set CL=/FS && uvx cmake --build llama.cpp/build --target llama-server --config Release"

echo "Setup complete. CUDA build done."
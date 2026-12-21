#!/usr/bin/env bash
# Shared POSIX build script for llama-server (used by Dockerfile and Linux/macOS).
# Local Windows + MSVC + CUDA builds use scripts/setup.sh instead.
#
# Environment overrides (optional):
#   LLAMA_CPP_COMMIT  pinned commit SHA (default: scripts/llama_commit.txt)
#   GGML_CUDA         ON/OFF (default: OFF)
#   GGML_METAL        ON/OFF (default: OFF)
#   GGML_NATIVE       ON/OFF (default: OFF for portable container binaries)
#   CUDA_ARCH         semicolon-separated SM list (default: 75;80;86;89;90)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
LLAMA_CPP_COMMIT="${LLAMA_CPP_COMMIT:-$(tr -d '[:space:]' < "${SCRIPT_DIR}/llama_commit.txt")}"
GGML_CUDA="${GGML_CUDA:-OFF}"
GGML_METAL="${GGML_METAL:-OFF}"
GGML_NATIVE="${GGML_NATIVE:-OFF}"
CUDA_ARCH="${CUDA_ARCH:-75;80;86;89;90}"

if [ -z "${LLAMA_CPP_COMMIT}" ]; then
    echo "ERROR: LLAMA_CPP_COMMIT is empty and scripts/llama_commit.txt is blank." >&2
    exit 1
fi

if [ ! -d "llama.cpp/.git" ]; then
    git init --quiet llama.cpp
    git -C llama.cpp remote add origin https://github.com/ggml-org/llama.cpp.git
fi

echo "==> Fetching llama.cpp commit ${LLAMA_CPP_COMMIT}"
git -C llama.cpp fetch --depth 1 origin "${LLAMA_CPP_COMMIT}"
git -C llama.cpp checkout --detach FETCH_HEAD

rm -rf llama.cpp/build

cmake_args=(
    -B llama.cpp/build
    -S llama.cpp
    -G Ninja
    -DCMAKE_BUILD_TYPE=Release
    -DBUILD_SHARED_LIBS=ON
    -DGGML_NATIVE="${GGML_NATIVE}"
    -DLLAMA_BUILD_TESTS=OFF
    -DLLAMA_BUILD_EXAMPLES=OFF
)

if [ "${GGML_CUDA}" = "ON" ]; then
    cmake_args+=(
        -DGGML_CUDA=ON
        -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}"
    )
    # In Docker builder stages, no real NVIDIA driver is mounted, so link
    # against the CUDA toolkit stub libcuda.so when present.
    cuda_home="${CUDA_HOME:-/usr/local/cuda}"
    cuda_stub_dir="${cuda_home}/lib64/stubs"
    if [ -d "${cuda_stub_dir}" ]; then
        cmake_args+=(-DCMAKE_LIBRARY_PATH="${cuda_stub_dir}")
        export LIBRARY_PATH="${cuda_stub_dir}${LIBRARY_PATH:+:${LIBRARY_PATH}}"
    fi
fi

if [ "${GGML_METAL}" = "ON" ]; then
    cmake_args+=(-DGGML_METAL=ON)
fi

echo "==> Configuring llama.cpp (GGML_CUDA=${GGML_CUDA}, GGML_METAL=${GGML_METAL}, GGML_NATIVE=${GGML_NATIVE})"
cmake "${cmake_args[@]}"

echo "==> Building llama-server target"
cmake --build llama.cpp/build --target llama-server --config Release

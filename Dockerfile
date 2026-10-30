# syntax=docker/dockerfile:1.4
# ===========================================================================
# cli-summariser — multi-stage Docker build (single file).
#
# One Dockerfile produces either a CPU image or a CUDA GPU image by toggling
# the `GGML_CUDA` build arg. The compose profiles `cpu` / `gpu` wire up the
# appropriate base images and args (see docker-compose.yml).
#
# Runtime contract read from src/cli_summariser/llm.py (NOT modified here):
#   PROJECT_ROOT          = Path(__file__).resolve().parents[2]  -> /app
#   PROJECT_ROOT/llama.cpp/build/bin/llama-server.exe            (hard-coded .exe)
#   PROJECT_ROOT/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf
#   PROJECT_ROOT/pyproject.toml + uv.lock
# llama.cpp is pinned to the same commit as scripts/setup.sh for parity.
# ===========================================================================

# ---- Build args (consumed before the first FROM) ------------------------
ARG LLAMA_CPP_COMMIT=5bda51bfbc62e64193221e639f6ad4e08767d760
ARG GGML_CUDA=OFF
ARG GGML_METAL=OFF
ARG CUDA_ARCH="86;89"
ARG MODEL_URL="https://huggingface.co/unsloth/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_K_M.gguf?download=true"
ARG MODEL_FILE=Llama-3.2-1B-Instruct-Q4_K_M.gguf
ARG DOWNLOAD_MODEL=true
ARG BUILDER_BASE=python:3.12-slim
ARG RUNTIME_BASE=python:3.12-slim

# ===========================================================================
# Stage 1 — builder: Python env (uv + venv), llama.cpp, model
# ===========================================================================
FROM ${BUILDER_BASE} AS builder

# Both base families are Ubuntu/Debian. NVIDIA CUDA images lack a Python
# interpreter; python:3.12-slim has one at /usr/local/bin/python3.12. We
# install python3.12 via apt only when it is missing so that the venv we
# create here symlinks to an interpreter path that also exists in the
# matching runtime image (keeps the copied venv valid in stage 2).
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
      build-essential cmake pkg-config git curl ca-certificates \
      poppler-utils && \
    if ! command -v python3.12 >/dev/null 2>&1; then \
      apt-get update && \
      apt-get install -y --no-install-recommends python3.12 python3.12-venv; \
    fi && \
    rm -rf /var/lib/apt/lists/*

# uv (single static binary) — identical install path on every base image.
ENV UV_INSTALL_DIR=/opt/uv
RUN curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/opt/uv sh
ENV PATH="/opt/uv:${PATH}"

WORKDIR /app

# Project metadata + source first, so the venv/venv-created layer is stable
# while source evolves. README.md is needed by the `uv_build` backend for
# long_description metadata during the editable install. (src layout kept at
# /app/src so parents[2] -> /app.)
COPY .python-version pyproject.toml uv.lock README.md ./
COPY src/ /app/src/

# Create the venv with a pinned Python 3.12, then sync main deps + the
# editable project. `--no-dev` keeps the runtime image lean; `--frozen`
# pins the lockfile. A BuildKit cache mount reuses wheels across builds.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv venv /app/.venv --python 3.12 && \
    uv sync --frozen --no-dev

# Make the venv the active environment for the remaining build steps.
ENV VIRTUAL_ENV=/app/.venv
ENV PATH="/app/.venv/bin:${PATH}"

# ---- Fetch llama.cpp source at the pinned commit ------------------------
RUN git init --quiet llama.cpp && \
    git -C llama.cpp fetch --quiet --depth 1 https://github.com/ggml-org/llama.cpp.git "${LLAMA_CPP_COMMIT}" && \
    git -C llama.cpp checkout --quiet FETCH_HEAD

# ---- Build llama.cpp at the pinned commit -------------------------------
# ARGs redeclared (in-stage) so they are visible to the RUN below.
ARG GGML_CUDA
ARG GGML_METAL
ARG CUDA_ARCH
RUN <<EOR
set -e
cuda_flag="${GGML_CUDA:-OFF}"
metal_flag="${GGML_METAL:-OFF}"
if [ "${cuda_flag}" = "ON" ]; then
  cmake -S llama.cpp -B llama.cpp/build \
    -G "Unix Makefiles" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX=/app/llama.cpp/build \
    -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF \
    -DGGML_CUDA=ON \
    -DLLAMA_METAL="${metal_flag}" \
    -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}" \
    -DCMAKE_EXE_LINKER_FLAGS="-L/usr/local/cuda/lib64/stubs -lcuda" \
    -DCMAKE_SHARED_LINKER_FLAGS="-L/usr/local/cuda/lib64/stubs -lcuda"
else
  cmake -S llama.cpp -B llama.cpp/build \
    -G "Unix Makefiles" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX=/app/llama.cpp/build \
    -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF \
    -DGGML_CUDA=OFF \
    -DLLAMA_METAL="${metal_flag}"
fi
cmake --build llama.cpp/build --target llama-server -- -j"$(nproc)"

# llm.py hard-codes `llama-server.exe` even on Linux/macOS: rename the freshly
# built binary so the path lookup succeeds WITHOUT editing source.
mv -f llama.cpp/build/bin/llama-server llama.cpp/build/bin/llama-server.exe

# Ship the CUDA backend alongside the server if it was built. The app
# (_has_cuda_support()) looks for `libggml-cuda.so` next to the exe. Recent
# llama.cpp may link it directly into bin/ (unversioned) OR emit a versioned
# SONAME (e.g. libggml-cuda.so.0). If the exact name is already present, leave
# it; otherwise copy the versioned file next to the exe. The guard prevents
# `cp` from copying a file onto itself (which errors "are the same file").
bin_dir=llama.cpp/build/bin
if [ ! -e "${bin_dir}/libggml-cuda.so" ]; then
  cuda_lib="$(find llama.cpp/build -name 'libggml-cuda.so.*' 2>/dev/null | head -n1)"
  if [ -n "${cuda_lib}" ]; then
    cp -L "${cuda_lib}" "${bin_dir}/libggml-cuda.so"
  fi
fi
ls -la "${bin_dir}"
EOR

# ---- Fetch the default GGUF model (skip for the GPU profile) ------------
# The GPU profile mounts the model as a named volume instead of baking the
# 1.5 GB file into the image; see docker-compose.yml.
ARG DOWNLOAD_MODEL
ARG MODEL_URL
ARG MODEL_FILE
RUN <<EOR
set -e
mkdir -p /app/models
if [ "${DOWNLOAD_MODEL}" = "true" ]; then
  echo "Downloading model from ${MODEL_URL}"
  curl -L "${MODEL_URL}" -o "/app/models/${MODEL_FILE}"
  ls -lh "/app/models/${MODEL_FILE}"
else
  echo "DOWNLOAD_MODEL=false: model left to caller (mounted volume)."
fi
EOR

# ===========================================================================
# Stage 2 — runtime: slim image, no build caches, only what the app needs
# ===========================================================================
FROM ${RUNTIME_BASE} AS runtime

ARG GGML_CUDA

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
      ca-certificates curl poppler-utils libgomp1 && \
    if ! command -v python3.12 >/dev/null 2>&1; then \
      apt-get update && \
      apt-get install -y --no-install-recommends python3.12 python3.12-venv; \
    fi && \
    rm -rf /var/lib/apt/lists/*

# uv (required by the ENTRYPOINT command `uv run ...`).
ENV UV_INSTALL_DIR=/opt/uv
RUN curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/opt/uv sh
ENV PATH="/opt/uv:${PATH}"

WORKDIR /app

# Copy the venv (built against the same interpreter family as this base).
COPY --from=builder /app/.venv /app/.venv
# Project metadata + editable source: keeps `uv run` project context valid and
# lets `import cli_summariser` resolve via the editable install.
COPY .python-version pyproject.toml uv.lock ./
COPY --from=builder /app/src ./src
# llama-server.exe (+ libggml-cuda.so for the GPU image) live under the bin dir.
COPY --from=builder /app/llama.cpp/build/bin /app/llama.cpp/build/bin
# Model: baked into the CPU image; empty dir is the mount point for GPU profile.
COPY --from=builder /app/models /app/models

ENV VIRTUAL_ENV=/app/.venv
ENV PATH="/app/.venv/bin:${PATH}"
ENV LD_LIBRARY_PATH="/app/llama.cpp/build/bin:${LD_LIBRARY_PATH:-}"
# Default the SQLite DB to a writable, volume-mountable location.
ENV CLI_SUMMARISER_DB_PATH=/app/data/summaries.db

RUN set -eux; \
    mkdir -p /app/data /app/llama.cpp/build/bin; \
    chmod 0755 /app/llama.cpp/build/bin/llama-server.exe; \
    [ -f /app/llama.cpp/build/bin/libggml-cuda.so ] && chmod 0755 /app/llama.cpp/build/bin/libggml-cuda.so || true

EXPOSE 8080

# `uv run --no-sync` reuses the venv built during `docker build` and avoids any
# network call at container start. Passing a command replaces the CMD argument.
ENTRYPOINT ["uv", "run", "--no-sync"]
CMD ["python", "-m", "src.cli_summariser.cli"]

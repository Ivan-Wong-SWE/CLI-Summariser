# syntax=docker/dockerfile:1.4
# ===========================================================================
# cli-summariser: multi-stage Docker build (single file).
#
# Profiles (see docker-compose.yml and README.md):
#   cpu  -> DOWNLOAD_MODEL=true : the GGUF model is baked into the image.
#   gpu  -> DOWNLOAD_MODEL=false: the model is bind-mounted from ./models at
#                                 runtime, so nothing is downloaded at build.
#           GGML_CUDA=ON builds the CUDA backend.
#
# Line endings must be LF. A CRLF inside a RUN turns `set -e` into `set -e\r`
# and /bin/sh fails with "Illegal option -". .gitattributes enforces LF.
#
# Runtime contract (see src/cli_summariser/llm.py):
#   PROJECT_ROOT          = Path(__file__).resolve().parents[2]  -> /app
#   PROJECT_ROOT/llama.cpp/build/bin/llama-server.exe   (hard-coded .exe)
#   PROJECT_ROOT/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf
#   PROJECT_ROOT/pyproject.toml + uv.lock
#
# Shared with the local setup (single source of truth):
#   scripts/llama_commit.txt  pinned llama.cpp commit
#   scripts/build_llama.sh    llama.cpp build (POSIX)
#   scripts/fetch_model.sh    default GGUF download and validation
# ===========================================================================

# ---- Build args (consumed before the first FROM) ------------------------
ARG LLAMA_CPP_COMMIT=""
ARG GGML_CUDA=OFF
ARG GGML_METAL=OFF
ARG CUDA_ARCH="86;89"
# Empty means "use the defaults in scripts/fetch_model.sh".
ARG MODEL_URL=""
ARG MODEL_FILE=""
# true for cpu (bake the model in), false for gpu (mount ./models instead).
ARG DOWNLOAD_MODEL=true
ARG BUILDER_BASE=python:3.12-slim
ARG RUNTIME_BASE=python:3.12-slim

# ===========================================================================
# Stage 1: builder. Python venv (copied to the runtime), llama.cpp build,
#          and optionally the model. The toolchain never ships.
# ===========================================================================
FROM ${BUILDER_BASE} AS builder

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
      build-essential cmake ninja-build pkg-config git curl ca-certificates \
      poppler-utils && \
    if ! command -v python3.12 >/dev/null 2>&1; then \
      apt-get update && \
      apt-get install -y --no-install-recommends python3.12 python3.12-venv; \
    fi && \
    rm -rf /var/lib/apt/lists/*

# uv (single static binary), same install path on every base image.
ENV UV_INSTALL_DIR=/opt/uv
RUN curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/opt/uv sh
ENV PATH="/opt/uv:${PATH}"

WORKDIR /app

# Project metadata and source first, so the venv layer is stable while source
# evolves. README.md is needed by the uv_build backend for long_description.
# The src layout keeps parents[2] -> /app.
COPY .python-version pyproject.toml uv.lock README.md ./
COPY src/ /app/src/

# Venv with a pinned Python 3.12, then main deps and the editable project.
# --no-dev keeps the runtime lean; --frozen pins the lockfile.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv venv /app/.venv --python 3.12 && \
    uv sync --frozen --no-dev

ENV VIRTUAL_ENV=/app/.venv
ENV PATH="/app/.venv/bin:${PATH}"

# ---- Fetch and build llama-server ---------------------------------------
# Logic lives in scripts/build_llama.sh. An empty LLAMA_CPP_COMMIT means
# scripts/llama_commit.txt.
ARG LLAMA_CPP_COMMIT
ARG GGML_CUDA
ARG GGML_METAL
ARG CUDA_ARCH
COPY scripts/build_llama.sh scripts/llama_commit.txt /app/scripts/
RUN set -eux; \
    commit="${LLAMA_CPP_COMMIT:-$(cat /app/scripts/llama_commit.txt)}"; \
    echo "==> llama.cpp commit: ${commit}"; \
    git init --quiet llama.cpp; \
    git -C llama.cpp remote add origin https://github.com/ggml-org/llama.cpp.git; \
    LLAMA_CPP_COMMIT="${commit}" \
    GGML_CUDA="${GGML_CUDA}" \
    GGML_METAL="${GGML_METAL}" \
    CUDA_ARCH="${CUDA_ARCH}" \
    bash /app/scripts/build_llama.sh

# ---- Model (cpu profile only) -------------------------------------------
# GPU builds skip this: the model is mounted from ./models at runtime, which
# would shadow anything baked into /app/models anyway.
ARG DOWNLOAD_MODEL
ARG MODEL_URL
ARG MODEL_FILE
COPY scripts/fetch_model.sh /app/scripts/
RUN set -eux; \
    if [ "${DOWNLOAD_MODEL}" = "true" ]; then \
        MODEL_URL="${MODEL_URL}" MODEL_FILE="${MODEL_FILE}" \
            bash /app/scripts/fetch_model.sh /app/models; \
    else \
        mkdir -p /app/models; \
        echo "==> DOWNLOAD_MODEL=false: model comes from a mount"; \
    fi

# ===========================================================================
# Stage 2: runtime. Slim image, no build tools, only what the app needs.
# ===========================================================================
FROM ${RUNTIME_BASE} AS runtime

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
      ca-certificates curl poppler-utils libgomp1 && \
    if ! command -v python3.12 >/dev/null 2>&1; then \
      apt-get update && \
      apt-get install -y --no-install-recommends python3.12 python3.12-venv; \
    fi && \
    rm -rf /var/lib/apt/lists/*

# uv (the ENTRYPOINT is `uv run --no-sync`).
ENV UV_INSTALL_DIR=/opt/uv
RUN curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/opt/uv sh
ENV PATH="/opt/uv:${PATH}"

WORKDIR /app

# The venv from stage 1. Both stages resolve python3.12 to the same path
# (python:3.12-slim -> /usr/local/bin/python3.12), so the copied symlinks stay valid.
COPY --from=builder /app/.venv /app/.venv
COPY .python-version pyproject.toml uv.lock ./
COPY --from=builder /app/src ./src
# llama-server.exe (+ libggml-cuda.so for the GPU image).
COPY --from=builder /app/llama.cpp/build/bin /app/llama.cpp/build/bin
# Model: baked into the cpu image; an empty mount point for the gpu profile.
COPY --from=builder /app/models /app/models

# Fail at build time, not container start, if the copied venv does not import.
RUN /app/.venv/bin/python -c "import cli_summariser; print('venv ok:', cli_summariser.__file__)"

ENV VIRTUAL_ENV=/app/.venv
ENV PATH="/app/.venv/bin:${PATH}"
ENV LD_LIBRARY_PATH="/app/llama.cpp/build/bin:${LD_LIBRARY_PATH:-}"
# Matches the README configuration table.
ENV CLI_SUMMARISER_DB_PATH=/app/data/summaries.db
ENV CLI_SUMMARISER_HOST=0.0.0.0
ENV PYTHONUNBUFFERED=1

RUN set -eux; \
    mkdir -p /app/data; \
    chmod 0755 /app/llama.cpp/build/bin/llama-server.exe; \
    if [ -f /app/llama.cpp/build/bin/libggml-cuda.so ]; then \
        chmod 0755 /app/llama.cpp/build/bin/libggml-cuda.so; \
    fi

EXPOSE 8080

# Reports healthy once the CLI has started llama-server and /health answers.
HEALTHCHECK --interval=15s --timeout=5s --start-period=90s --retries=5 \
    CMD curl -fsS http://127.0.0.1:8080/health || exit 1

# `uv run --no-sync` reuses the venv built at image build time and makes no
# network call at container start.
ENTRYPOINT ["uv", "run", "--no-sync"]
CMD ["python", "-m", "src.cli_summariser.cli"]
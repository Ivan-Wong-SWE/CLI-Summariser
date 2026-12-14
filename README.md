# pdfsum - CLI Summarizer

A convenient and resource-efficient command-line interface (CLI) for summarizing complex documents like PDFs, entire websites using local, zero-token-cost Large Language Models (LLMs) through chunking (no upload limit or external tools required! A workaround to context token limits).

This project demonstrates a full, end-to-end MLOps pipeline designed for maximum efficiency and minimal cost (free minus electricity).

## (Future) Features & Achievements

This solution showcases advanced skills in data pipeline engineering and optimized AI deployment:

*   **Edge AI Integration:** Engineered a complete, zero-token-cost AI pipeline by integrating local LLM inference (`llama.cpp`) with external data parsers, demonstrating proficiency in running high-performance models in a resource-constrained environment.
*   **Automation & Workflow Design:** Developed a robust, end-to-end solution using Bash scripting to automate complex multi-stage data processing (PDF → Text Extraction → LLM Summarization), significantly reducing manual data handling time.
*   **System Optimization:** Architected the solution to prioritize computational efficiency, utilizing local, quantized models (GGUF) over cloud APIs to eliminate variable costs and latency, showcasing a commitment to efficient MLOps.
*   **Data Pipeline Engineering:** Mastered the data flow from unstructured format (e.g. PDF) through extraction layers to structured LLM input, demonstrating strong skills in parsing, pre-processing, and prompt engineering.

## How to Get Started

`cli-summariser` can be run locally or in Docker. The Docker images build
`llama.cpp` from the pinned commit in `scripts/setup.sh` and ship the
`llama-server` binary renamed to `llama-server.exe` (the code in
`src/cli_summariser/llm.py` hard-codes that name regardless of platform — the
filesystem is named to match it, no source edits required).

Inside the container the project root is `/app`, so the runtime contract holds:
`llama.cpp/build/bin/llama-server.exe`, `models/<gguf>`, and the SQLite store
under `/app/data`. The app listens on `127.0.0.1:8080` (health at `/health`),
mapped to host port `8080`.

### Local (Windows + CUDA GPU)

Requires Visual Studio 2022 (MSVC `vcvars64.bat`) and the CUDA toolkit at
`C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.x`. Then:

```bash
bash scripts/setup.sh          # clones llama.cpp, downloads the model, builds server
uv sync                        # installs dependencies + the editable project
uv run python -m src.cli_summariser.cli   # or: uv run cli-summariser
```

### Docker (CPU — any platform)

CPU build works on Linux, macOS (Docker Desktop), and Windows. The ~1.5 GB model
is downloaded at build time and baked into the image.

```bash
docker compose --profile cpu build
docker compose --profile cpu up        # starts llama-server on :8080 and the CLI
```

To run an ad-hoc command in the CPU image:

```bash
docker compose --profile cpu run --rm cli python -c \
  "import cli_summariser; from cli_summariser.llm import PROJECT_ROOT; print(PROJECT_ROOT)"
```

### Docker (GPU / CUDA — Linux only)

```bash
docker compose --profile gpu up --build        # CUDA image + --gpus all
```

Attach a model (the GPU image ships without one) — bind-mount a `.gguf`:

```bash
docker compose --profile gpu up --build \
  --mount type=bind,src="$HOME/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf",dst=/app/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf
```

or override the model URL used at build time with `--build-arg MODEL_URL=...`:

```bash
docker compose --profile gpu build --build-arg MODEL_URL="file:///models/foo.gguf"
```

### Ports & key paths

| What | Container path / URL |
| --- | --- |
| llama-server binary | `/app/llama.cpp/build/bin/llama-server.exe` (+ `libggml-cuda.so` for GPU) |
| Model (GGUF) | `/app/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf` |
| llama-server listen | `127.0.0.1:8080` (`/health` for readiness) |
| Published port | `8080` on the host |
| SQLite store | `/app/data/summaries.db` (override with `CLI_SUMMARISER_DB_PATH`) |
| Model path override | `CLI_SUMMARISER_MODEL_PATH` env var |

### What is NOT covered

- **CUDA is Linux-only.** The `gpu` profile uses NVIDIA CUDA images and requires
  `nvidia-container-toolkit`. It will not run on macOS or Windows.
- **macOS GPU is Metal, not CUDA.** Apple Silicon can run the `cpu` image, but it
  cannot use the CUDA `gpu` image. A CPU+/-Metal build can be produced locally
  with `--build-arg GGML_METAL=ON` (requires a macOS llama.cpp build host); this
  is documented but not provided as a prebuilt image.

## History & asking questions

Summaries are kept in a local SQLite database so previous work stays available:

- **View an old summary** reprints one of the last 10 summaries.
- **Ask a question** answers a question about a stored summary using its original source text.

### Where the data lives

The database is created inside the project as `summaries.db` (with `-wal`/`-shm`
sidecars while it is open). Set `CLI_SUMMARISER_DB_PATH` to put it somewhere
else — the test suite uses this to keep off the working tree.

Only the 10 most recent summaries are retained; older rows are dropped as new
ones are saved.

### How questions are answered

The source text of each summary is stored chunk-by-chunk. When a question is
asked, the chunks most relevant to it are selected and only those are sent to
the model, along with the final summary — not the whole document. Answers are
cached in the database keyed on the source, the question, and the exact chunks
used, so repeating a question costs no model call at all.

Relevant chunks are chosen by lexical overlap between the question and each
chunk. That is a cheap heuristic rather than semantic search; it is fast and
works well at this scale, but it is not an embedding index.

## Benchmark: direct vs pipeline

`benchmark.py` compares two arms on a PDF (or `.txt`):

- **direct**: one streaming `/v1/chat/completions` request with the whole extracted
  text and the plain prompt `summarise the following`; no `max_tokens`, no
  temperature, no system prompt. This is the unmodified UI-style baseline.
- **pipeline**: the real `summarise()` path (`extract_text` → `chunk_text` →
  `chunk_summarise` → `reduce_many_summaries`), with timings instrumented around
  the existing calls. Its caps stay inside `cli_summariser`; measurement only.

```bash
uv run python benchmark.py --pdf biomechanics.pdf
```

**Findings**
Across tested documents (~48.4k prompt tokens), chunking reduces median per-call time-to-first-token by up to 18x (12.55s to 0.70s) and per-token total generation time by up to 6x (46.6 ms/tok to 7.9 ms/tok), while keeping final output bounded to 500 tokens. However, total wall-clock duration increases by up to 1.66x (13.68s vs. 8.25s on ~11.5k tokens; 42.85s vs. 27.98s on ~48.4k tokens) due to making up to 21 LLM calls and generating up to 5,405 aggregate completion tokens.

## Dependencies

- `click`: For building the command-line interface.
- `pydantic`: For data validation and structured output.
- `llama.cpp`/GGUF Models: For local LLM inference.

---
*Built with a focus on zero-cost, convenience, efficiency and autonomy (privacy is a bonus).*
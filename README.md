# CLI Summarizer

CLI Summarizer is a command-line tool for summarizing PDFs, web pages, and text files with local GGUF language models. It chunks long inputs to work within model context limits and stores summaries and source text locally for follow-up questions.

## Features

* Built a Python CLI that extracts text from PDFs, web pages, and local files, then summarizes long inputs with a local GGUF model using chunking and map/reduce.
* Added SQLite persistence for summaries and source chunks, enabling users to revisit summaries and ask questions against saved source material.
* Packaged CPU and CUDA deployment paths with Docker Compose and scripts for building or fetching the local inference runtime.

## How to Get Started

### Local (Windows + CUDA GPU)

Requires Visual Studio 2022 (MSVC) and the CUDA toolkit.

```bash
bash scripts/setup.sh
uv run cli-summariser
```

### Docker (CPU)

```bash
docker compose --profile cpu build
docker compose --profile cpu run --rm cli
```

The CLI starts `llama-server` on loopback (`127.0.0.1:8080`) inside the container for the duration of your interactive session and shuts it down when you exit.

### Docker (GPU / CUDA, Linux only)

Requires `nvidia-container-toolkit`. Place the model in `./models` first:

```bash
mkdir -p models
cp /path/to/Llama-3.2-1B-Instruct-Q4_K_M.gguf models/
docker compose --profile gpu build
docker compose --profile gpu run --rm cli-gpu
```

## Configuration

| Setting | Default |
| --- | --- |
| Model file | `models/Llama-3.2-1B-Instruct-Q4_K_M.gguf` |
| llama-server host | `127.0.0.1` (loopback only) |
| llama-server port | `8080` |
| Max context cap (`CLI_SUMMARISER_MAX_CTX`) | `8192` |
| Database (`CLI_SUMMARISER_DB_PATH`) | `summaries.db` locally, `/app/data/summaries.db` in Docker |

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

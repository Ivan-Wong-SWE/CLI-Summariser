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

## Dependencies

- `click`: For building the command-line interface.
- `pydantic`: For data validation and structured output.
- `llama.cpp`/GGUF Models: For local LLM inference.

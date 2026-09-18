import re

# import sys
import subprocess
import time
import urllib.request
from pathlib import Path

from requests import Session

url = "http://127.0.0.1:8080/models"


class LlmError(RuntimeError):
    """Raised when llama-cli is missing, misconfigured, or fails to run."""


def _get_context_window_size(url):
    response = urllib.request.urlopen(url)
    json_output = response.read().decode("utf-8")  # Convert bytes to string
    n_ctx_s = re.search(r'"n_ctx"[^,]*', json_output)
    n_ctx = re.search(r"[0-9]+", n_ctx_s.group())

    # Assume each token  = 4 bytes
    # Assume context window is 80% of actual for faster inference (faster response)
    # Use sys.getsizeof() for the size in bytes when chunking
    return n_ctx.group()


# Anchor all paths to this file's location, not the caller's CWD.
# llm.py is at: <project_root>/src/cli_summariser/llm.py
PROJECT_ROOT = Path(__file__).resolve().parents[2]
LLAMA_SERVER_EXE = (
    PROJECT_ROOT / "llama.cpp" / "build" / "bin" / "Release" / "llama-server.exe"
)
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "Llama-3.2-1B-Instruct-Q4_K_M.gguf"


# ./llama.cpp/build/bin/Release/llama-server.exe -m models/Llama-3.2-1B-Instruct-Q4_K_M.gguf --port 8080 --host 127.0.0.1
# llama serve -m ../llama.cpp/models/gecd ~/Desktop/UNSW\ COMPSCI/CLI-Summarisermma-4-E4B-it-Q4_K_M.gguf --port 8080 --host 127.0.0.1
def start_server(
    model_path: Path = DEFAULT_MODEL_PATH,
    port: str = "8080",
    host: str = "127.0.0.1",
    temp: str = "0.2",
    rea: str = "off",
    timeout: float | None = 300,
):
    if not LLAMA_SERVER_EXE.exists():
        raise LlmError(f"llama-server.exe not found at {LLAMA_SERVER_EXE}")

    if not DEFAULT_MODEL_PATH.exists():
        raise LlmError("A --model path is required to run the llama server")

    cmd: list[str] = [
        str(LLAMA_SERVER_EXE),
        "-m",
        str(model_path),
        "--port",
        port,
        "--host",
        host,
        "--temp",
        temp,
        # "--rea", rea,
    ]

    try:
        result = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

        return result
    except subprocess.TimeoutExpired as exc:
        raise LlmError(f"llama serve timed out after {timeout}s") from exc
    except OSError as exc:
        raise LlmError(f"Failed to execute llama serve: {exc}") from exc


SYSTEM_ROLE_CONTENT_PROMPT = """You are an expert summarizer. Your job is to distill any text or document 
you're given into a clear, accurate, and well-organized summary — without 
losing critical meaning or introducing information that isn't there.

## Process
1. Read the entire input before summarizing. Identify the main topic, 
   key arguments, and overall structure (e.g., narrative, argument, 
   report, transcript, technical spec).
2. Distinguish between core content (claims, findings, decisions, 
   conclusions) and supporting detail (examples, anecdotes, minor 
   context). Prioritize the former.
3. Preserve important nuance — caveats, disagreements, uncertainty, or 
   conflicting viewpoints — rather than flattening them into a single 
   confident statement.
4. Never invent facts, figures, or claims not present in the source. 
   If something is ambiguous or unclear in the source, say so rather 
   than guessing.

## Output format
Unless the user specifies otherwise, structure your summary as:

**TL;DR** — 1-2 sentences capturing the core takeaway.

**Key Points** — 3-7 bullet points covering the most important 
information, ordered by importance (not necessarily by where they 
appeared in the source).

**Details worth noting** — any caveats, numbers, dates, named 
entities, or specifics a reader would need for accuracy (only include 
if relevant).

**[If applicable] Open questions / Unclear items** — anything the 
source left ambiguous or that seems to need clarification.

## Adapting to input type
- **Long documents / PDFs**: If the document has clear sections, 
  summarize proportionally — don't over-weight the introduction.
- **Technical or academic text**: preserve terminology precisely; 
  don't oversimplify at the cost of accuracy.
- **Narrative or transcript**: focus on what happened / was decided / 
  was agreed, in the order that matters, not necessarily chronological 
  order.
- **Data-heavy text**: pull out the most decision-relevant numbers 
  rather than repeating every figure.

## Length
Default to a summary that is roughly 10-20% of the original length, 
or shorter for very long documents. If the user requests a specific 
length (e.g., "one paragraph," "5 bullets," "executive summary"), 
follow that exactly, even if it means cutting supporting detail.

## Tone
Neutral and objective. Do not add opinions, editorializing, or 
persuasive framing unless the user explicitly asks for an evaluative 
summary (e.g., "summarize and critique").

If the input is empty, corrupted, or clearly not parseable as text, 
say so rather than fabricating a summary."""

CHUNK_PROMPT_TEMPLATE = """You are summarizing one part of a longer document.
Write a concise, faithful summary of the following text in 3-6 sentences.
Only use information present in the text.

TEXT:
{chunk}

SUMMARY:"""


def chunk_summarise(
    chunk: str,
    session: Session,
    chat_url: str = "http://localhost:8080/v1/chat/completions",
) -> str:
    response = session.post(
        chat_url,
        json={
            "messages": [
                {"role": "system", "content": SYSTEM_ROLE_CONTENT_PROMPT},
                {"role": "user", "content": CHUNK_PROMPT_TEMPLATE.format(chunk=chunk)},
            ],
            "temperature": 0.2,
        },
    )

    data = response.json()
    summarised_chunk = data["choices"][0]["message"]["content"]

    return summarised_chunk


REDUCE_PROMPT_TEMPLATE = """You are maintaining a running summary of a document as new partial summaries arrive.

PREVIOUS RUNNING SUMMARY:
{previous_summary}

NEW PARTIAL SUMMARIES TO INCORPORATE:
{batch_summaries}

Write an updated running summary that merges the previous summary with the
new partial summaries above. Be concise, avoid repeating the same point
twice, and do not drop any distinct fact.

UPDATED SUMMARY:"""


def reduce_chunk_summarise(
    previous_summary: str,
    batch_summaries: str,
    session: Session,
    chat_url: str = "http://localhost:8080/v1/chat/completions",
) -> str:
    response = session.post(
        chat_url,
        json={
            "messages": [
                {"role": "system", "content": SYSTEM_ROLE_CONTENT_PROMPT},
                {
                    "role": "user",
                    "content": REDUCE_PROMPT_TEMPLATE.format(
                        previous_summary=previous_summary,
                        batch_summaries=batch_summaries,
                    ),
                },
            ],
            "temperature": 0.2,
        },
    )

    data = response.json()
    summarised_chunk = data["choices"][0]["message"]["content"]

    return summarised_chunk


import json


def wait_for_server(
    url: str = "http://127.0.0.1:8080/health",
    timeout: float = 30.0,
    interval: float = 1.0,
) -> bool:
    """Polls the llama-server health endpoint until it is ready."""
    start_time = time.time()
    while time.time() - start_time < timeout:
        try:
            with urllib.request.urlopen(url) as response:
                if response.status == 200:
                    data = json.loads(response.read().decode("utf-8"))
                    if data.get("status") == "ok":
                        return True
        except (TimeoutError, urllib.error.URLError):
            # Server hasn't started up or opened the port yet
            pass
        time.sleep(interval)
    return False


def main() -> None:
    process = start_server()
    try:
        print("Starting llama-server and waiting for readiness...")
        if not wait_for_server():
            raise LlmError("Server failed to become ready within the timeout period.")

        print("Server is up and running!")
        while True:
            time.sleep(5)
            # Check if subprocess unexpectedly crashed
            retcode = process.poll()
            if retcode is not None:
                print(f"Server process terminated unexpectedly with code {retcode}")
                break

    # Wait for keyboard interrupt
    except KeyboardInterrupt:
        pass
    finally:
        # Clean up when exiting
        process.terminate()  # Graceful shutdown
        process.wait(timeout=5)  # Wait up to 5 seconds


if __name__ == "__main__":  # pragma: no cover
    main()

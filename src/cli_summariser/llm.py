import os
import platform
import re
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path

from requests import Session

url = "http://127.0.0.1:8080/models"

MAX_PARALLEL_REQUESTS = 4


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


def has_compatible_gpu() -> bool:
    """Detects if an NVIDIA GPU or Apple Silicon Mac is available."""
    if platform.system() == "Darwin":
        return True

    if shutil.which("nvidia-smi"):
        try:
            result = subprocess.run(
                ["nvidia-smi"], capture_output=False, text=False, timeout=2, check=False
            )
            return result.returncode == 0
        except (subprocess.SubprocessError, OSError):
            pass

    return False


PROJECT_ROOT = Path(__file__).resolve().parents[2]
LLAMA_SERVER_EXE = (
    PROJECT_ROOT / "llama.cpp" / "build" / "bin" / "Release" / "llama-server.exe"
)
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "Llama-3.2-1B-Instruct-Q4_K_M.gguf"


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

    use_gpu = has_compatible_gpu()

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
        "--cache-prompt",
        "-n",
        "512",
        "-cb",
    ]

    if use_gpu:
        cmd.extend(
            [
                "-ngl",
                "999",
                "--flash-attn",
                "on",
                "--cache-type-k",
                "q8_0",
                "--cache-type-v",
                "q8_0",
                "-b",
                "4096",
                "-ub",
                "1024",
                "-np",
                str(MAX_PARALLEL_REQUESTS),
            ]
        )
    else:
        physical_cores = max(1, (os.cpu_count() or 8) // 2)
        cmd.extend(
            [
                "-ngl",
                "0",
                "-t",
                str(physical_cores),
                "--cache-type-k",
                "f16",
                "--cache-type-v",
                "f16",
                "-b",
                "512",
                "-ub",
                "128",
                "-np",
                "2",
            ]
        )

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


SYSTEM_ROLE_CONTENT_PROMPT = """You are a concise summarizer. Extract only critical facts, decisions, and findings.
Be direct. Avoid repetition and filler.

Adjust detail level based on input size:
- For small inputs (< 2000 tokens): Preserve nuance and context.
- For large inputs (≥ 2000 tokens): Focus on high-level themes and critical decisions."""

CHUNK_PROMPT_TEMPLATE = """Summarize the following text concisely.
- If text is short (< 1500 tokens): Provide 2–3 sentences.
- If text is longer (≥ 1500 tokens): Provide 4–5 bullet points.

Omit examples and minor context.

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
            "temperature": 0.1,
            "max_tokens": 200,
        },
        # timeout=timeout,
    )

    data = response.json()
    return data["choices"][0]["message"]["content"]


REDUCE_COMBINE_TOKEN_LIMIT = 1500

COMBINE_PROMPT_TEMPLATE = """Merge the following summaries into a single summary. Remove duplicate information and keep only distinct facts.

{summaries_block}

OUTPUT (concise, no redundancy, preserve all distinct facts):"""


def reduce_many_summaries(
    summaries: list[str],
    session: Session,
    chat_url: str = "http://localhost:8080/v1/chat/completions",
) -> str:
    summaries_block = "\n\n".join(
        f"SUMMARY {i + 1}:\n{s}" for i, s in enumerate(summaries)
    )
    response = session.post(
        chat_url,
        json={
            "messages": [
                {"role": "system", "content": SYSTEM_ROLE_CONTENT_PROMPT},
                {
                    "role": "user",
                    "content": COMBINE_PROMPT_TEMPLATE.format(
                        summaries_block=summaries_block
                    ),
                },
            ],
            "temperature": 0.1,
            "max_tokens": 500,
        },
        # timeout=timeout,
    )

    data = response.json()
    return data["choices"][0]["message"]["content"]


import json


def wait_for_server(
    url: str = "http://127.0.0.1:8080/health",
    timeout: float = 30.0,
    interval: float = 1.0,
) -> bool:
    start_time = time.time()
    while time.time() - start_time < timeout:
        try:
            with urllib.request.urlopen(url) as response:
                if response.status == 200:
                    data = json.loads(response.read().decode("utf-8"))
                    if data.get("status") == "ok":
                        return True
        except (TimeoutError, urllib.error.URLError):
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
            retcode = process.poll()
            if retcode is not None:
                print(f"Server process terminated unexpectedly with code {retcode}")
                break

    except KeyboardInterrupt:
        pass
    finally:
        process.terminate()
        process.wait(timeout=5)


if __name__ == "__main__":  # pragma: no cover
    main()

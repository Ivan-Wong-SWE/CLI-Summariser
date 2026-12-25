import math
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

from requests import Session

from .chunking import quiet_llama_cpp, token_count

SERVER_PORT = os.environ.get("CLI_SUMMARISER_PORT", "8080")
url = f"http://127.0.0.1:{SERVER_PORT}/models"
CHAT_URL = f"http://localhost:{SERVER_PORT}/v1/chat/completions"

MAX_PARALLEL_REQUESTS = 2
# GPU can handle 2 parallel slots; CPU benefits from 1 to avoid context switching.
CPU_PARALLEL_SLOTS = 1
# Bound runtime KV cache allocation so 2 parallel GPU slots fit in 4-8 GB VRAM
# even when the model advertises a 128k+ native context window.
DEFAULT_MAX_CTX = 8192

# Windows delivers console control events (Ctrl+C / Ctrl+Break) to every process
# attached to the console, so give the server its own process group.
SERVER_CREATIONFLAGS = (
    getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    if platform.system() == "Windows"
    else 0
)


def _get_native_context_size(model_path: Path) -> int:
    from llama_cpp import Llama

    with quiet_llama_cpp():
        llm = Llama(model_path=str(model_path), vocab_only=True, verbose=False)

    return int(llm.metadata["llama.context_length"])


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
                ["nvidia-smi"],
                stdout=subprocess.DEVNULL,
                timeout=2,
                check=False,
            )
            return result.returncode == 0
        except (subprocess.SubprocessError, OSError):
            pass

    return False


def _llama_server_binary_name() -> str:
    return "llama-server.exe" if platform.system() == "Windows" else "llama-server"


def _cuda_library_name() -> str:
    return "ggml-cuda.dll" if platform.system() == "Windows" else "libggml-cuda.so"


PROJECT_ROOT = Path(__file__).resolve().parents[2]
LLAMA_SERVER_EXE = (
    PROJECT_ROOT / "llama.cpp" / "build" / "bin" / _llama_server_binary_name()
)
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "Llama-3.2-1B-Instruct-Q4_K_M.gguf"


# Check if the platform has cuda (ggml-cuda.dll for windows, libggml-cuda.so for linux/macos)
def _has_cuda_support() -> bool:
    return (LLAMA_SERVER_EXE.parent / _cuda_library_name()).exists()


# Reads the first 10 lines of the server's stderr for the startup checks, then
# keeps draining the pipe for the life of the process.
def _read_startup_stderr(process: subprocess.Popen, timeout: float = 1.0) -> str:
    lines: list[str] = []

    def _reader():
        # The pipe has to keep being read for as long as the server runs: once it
        # fills, the server blocks writing its log and requests start failing.
        try:
            for line in process.stderr:
                if len(lines) < 10:
                    lines.append(line)
        except (ValueError, OSError, TypeError):
            pass

    reader = threading.Thread(target=_reader, daemon=True, name="llama-server-stderr")
    reader.start()
    reader.join(timeout)
    return "".join(lines)


def start_server(
    model_path: Path = DEFAULT_MODEL_PATH,
    port: str = SERVER_PORT,
    host: str = "127.0.0.1",
    temp: str = "0.2",
    rea: str = "off",
    timeout: float | None = 300,
):
    if not LLAMA_SERVER_EXE.exists():
        raise LlmError(f"{LLAMA_SERVER_EXE.name} not found at {LLAMA_SERVER_EXE}")

    if not Path(model_path).exists():
        raise LlmError(f"Model not found at {model_path}")

    use_gpu = has_compatible_gpu()

    if use_gpu and not _has_cuda_support():
        cuda_lib = _cuda_library_name()
        print(
            "WARNING: NVIDIA GPU detected but llama-server was not built with "
            f"CUDA support (no {cuda_lib} found). GPU offloading (-ngl 999) "
            "will be silently ignored. Rebuild llama.cpp with -DGGML_CUDA=ON.",
            file=sys.stderr,
        )

    native_ctx = _get_native_context_size(model_path)
    max_ctx = int(os.environ.get("CLI_SUMMARISER_MAX_CTX", str(DEFAULT_MAX_CTX)))
    ctx_size = min(native_ctx, max_ctx)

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
        "-c",
        str(ctx_size),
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
                "q8_0",
                "--cache-type-v",
                "q8_0",
                "-b",
                "2048",
                "-ub",
                "512",
                "-np",
                str(CPU_PARALLEL_SLOTS),
                "--flash-attn",
                "on",
            ]
        )

    try:
        result = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            creationflags=SERVER_CREATIONFLAGS,
        )

        # Always drain: on GPU the first lines feed the warning check below, on
        # CPU they are discarded but the pipe still must not fill up.
        startup_output = _read_startup_stderr(result, timeout=1.0 if use_gpu else 0.0)
        if use_gpu and "compiled without gpu support" in startup_output.lower():
            print(
                "WARNING: llama-server reports it was compiled without GPU "
                "support. GPU offloading (-ngl 999) will be silently "
                "ignored. Rebuild llama.cpp with -DGGML_CUDA=ON.",
                file=sys.stderr,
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
    chat_url: str = CHAT_URL,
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
MIN_FINAL_REDUCE_TOKENS = 250
MAX_FINAL_REDUCE_TOKENS = 2000
MIN_INTERMEDIATE_REDUCE_TOKENS = 200
MAX_INTERMEDIATE_REDUCE_TOKENS = 700
REDUCE_PROMPT_OVERHEAD_TOKENS = 512

COMBINE_PROMPT_TEMPLATE = """Merge the following summaries into a single summary. Remove duplicate information and keep only distinct facts.
Generate a concise output proportional to the input (target roughly {target_words} words), include any relevant section headers

{summaries_block}"""


def _clamp(value: int, low: int, high: int) -> int:
    return max(low, min(high, value))


def _compute_reduce_budget(
    batch_tokens: int,
    *,
    source_tokens: int | None = None,
    is_final: bool = True,
    context_tokens: int | None = None,
) -> tuple[int, int]:
    """Return ``(target_tokens, max_tokens)`` scaled to input size."""
    if is_final:
        effective_tokens = (
            source_tokens if source_tokens is not None else max(batch_tokens, 0) * 4
        )
        target = _clamp(
            int(160 + 2.2 * math.sqrt(max(effective_tokens, 0))),
            MIN_FINAL_REDUCE_TOKENS,
            MAX_FINAL_REDUCE_TOKENS,
        )
    else:
        target = _clamp(
            int(max(batch_tokens, 0) * 0.45),
            MIN_INTERMEDIATE_REDUCE_TOKENS,
            MAX_INTERMEDIATE_REDUCE_TOKENS,
        )

    max_tokens = math.ceil(target * 1.25)
    if context_tokens is not None:
        headroom = max(
            64, context_tokens - batch_tokens - REDUCE_PROMPT_OVERHEAD_TOKENS
        )
        max_tokens = min(max_tokens, headroom)
        target = min(target, max_tokens)

    return target, max_tokens


def reduce_many_summaries(
    summaries: list[str],
    session: Session,
    chat_url: str = "http://localhost:8080/v1/chat/completions",
    *,
    max_tokens: int | None = None,
    source_tokens: int | None = None,
    is_final: bool = True,
    context_tokens: int | None = None,
) -> str:
    summaries_block = "\n\n".join(
        f"SUMMARY {i + 1}:\n{s}" for i, s in enumerate(summaries)
    )
    batch_tokens = token_count(summaries_block) if summaries_block else 0
    target_tokens, computed_max = _compute_reduce_budget(
        batch_tokens,
        source_tokens=source_tokens,
        is_final=is_final,
        context_tokens=context_tokens,
    )
    effective_max_tokens = max_tokens if max_tokens is not None else computed_max
    target_words = max(50, int(target_tokens * 0.75))
    response = session.post(
        chat_url,
        json={
            "messages": [
                {"role": "system", "content": SYSTEM_ROLE_CONTENT_PROMPT},
                {
                    "role": "user",
                    "content": COMBINE_PROMPT_TEMPLATE.format(
                        summaries_block=summaries_block,
                        target_words=target_words,
                    ),
                },
            ],
            "temperature": 0.1,
            "max_tokens": effective_max_tokens,
        },
        # timeout=timeout,
    )

    data = response.json()
    return data["choices"][0]["message"]["content"]


QA_SYSTEM_ROLE_PROMPT = """You answer questions using ONLY the supplied context.
If the context does not contain the answer, say so plainly.
Never invent facts that are not in the context."""

QA_PROMPT_TEMPLATE = """CONTEXT:
{context}

QUESTION: {question}

ANSWER:"""


def answer_question(
    question: str,
    context: str,
    session: Session,
    chat_url: str = CHAT_URL,
) -> str:
    response = session.post(
        chat_url,
        json={
            "messages": [
                {"role": "system", "content": QA_SYSTEM_ROLE_PROMPT},
                {
                    "role": "user",
                    "content": QA_PROMPT_TEMPLATE.format(
                        context=context, question=question
                    ),
                },
            ],
            "temperature": 0.1,
            "max_tokens": 300,
        },
    )

    data = response.json()
    return data["choices"][0]["message"]["content"]


import json


def wait_for_server(
    url: str = f"http://127.0.0.1:{SERVER_PORT}/health",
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

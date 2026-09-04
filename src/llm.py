import urllib.request
from pathlib import Path
from typing import Union
from urllib.parse import urlparse
from pypdf import PdfReader
from typing import List, Optional
import re
import sys
import subprocess

url = "http://127.0.0.1:8081/models"

class LlmError(RuntimeError):
    """Raised when llama-cli is missing, misconfigured, or fails to run."""

def _get_context_window_size(url):
    response = urllib.request.urlopen(url)
    json_output = response.read().decode('utf-8')  # Convert bytes to string
    n_ctx_s = re.search(r'"n_ctx"[^,]*', json_output)
    n_ctx = re.search(r'[0-9]+', n_ctx_s.group())

    # Assume each token  = 4 bytes
    # Assume context window is 80% of actual for faster inference (faster response)
    # Use sys.getsizeof() for the size in bytes when chunking
    return n_ctx.group()

# llama serve -m ../llama.cpp/models/gemma-4-E4B-it-Q4_K_M.gguf --port 8081 --host 127.0.0.1
def start_server(
    model_path: Path = "../llama.cpp/models/gemma-4-E4B-it-Q4_K_M.gguf",
    port: str = "8080",
    host: str = "127.0.0.1",
    temp: str = "0.2",
    rea: str = "off",
    timeout: Optional[float] = 300,
):
    # if not model_path:
    #     raise LlmError("A --model path is required to run the llama server")

    cmd: List[str] = [
        "llama", "serve",
        "-m", str(model_path),
        "--port", port,
        "--host", host,
        "--temp", temp,
        # "--rea", rea,
    ]

    try:
        result = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        print("Running server rn")
    except subprocess.TimeoutExpired as exc:
        raise LlmError(f"llama serve timed out after {timeout}s") from exc
    except OSError as exc:
        raise LlmError(f"Failed to execute llama serve: {exc}") from exc

    if result.returncode != 0:
        raise LlmError(
            f"llama serve exited with code {result.returncode}: "
            f"{result.stderr.strip()}"
        )

if __name__ == "__main__":
    process = start_server()
    try:
        # Your program runs while llama serve is in background
        pass
    finally:
        # Clean up when exiting
        process.terminate()  # Graceful shutdown
        process.wait(timeout=5)  # Wait up to 5 seconds
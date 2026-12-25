import os
import re
import sys
import urllib.request
from contextlib import contextmanager
from io import StringIO
from pathlib import Path


class ChunkingError(RuntimeError):
    """Raised when chunking somehow goes horribly wrong"""


# Get the absolute path to the model, relative to this file
module_dir = Path(__file__).parent.parent.parent  # Navigate to project root
default_model_path = module_dir / "models/Llama-3.2-1B-Instruct-Q4_K_M.gguf"
model_path = Path(os.environ.get("CLI_SUMMARISER_MODEL_PATH", default_model_path))

_llm = None  # lazily initialized

_llama_cpp_fd_redirection_disabled = False


def _disable_llama_cpp_fd_redirection() -> None:
    """Stop llama_cpp from dup2-ing fds 1 and 2 while it loads a model.

    ``Llama(verbose=False)`` wraps its model load in
    ``llama_cpp._utils.suppress_stdout_stderr``, which points fds 1 and 2 at
    devnull and restores them afterwards. On Windows that also replaces the
    process's ``STD_OUTPUT_HANDLE`` and closes the previous one, and both click
    and prompt_toolkit cache that handle (click when it is imported,
    prompt_toolkit on its first prompt). Every console write after a model load
    then dies with ``OSError: Windows error: 6``, and the next prompt raises
    ``NoConsoleScreenBufferError`` and kills the interactive loop.

    llama.cpp's C++ logs already reach Python through llama_cpp's own log
    callback (``llama_cpp/_logger.py``), which only prints at ERROR level when
    ``verbose=False``, so the redirection buys nothing. ``quiet_llama_cpp``
    silences that callback for the duration of a load instead.
    """
    global _llama_cpp_fd_redirection_disabled
    if _llama_cpp_fd_redirection_disabled:
        return

    import llama_cpp._utils as llama_cpp_utils

    # Direct assignment is deliberate: it patches every reference llama_cpp holds.
    suppress = llama_cpp_utils.suppress_stdout_stderr
    suppress.__enter__ = lambda self: self  # type: ignore[method-assign]
    suppress.__exit__ = lambda self, *exc: None  # type: ignore[method-assign]
    _llama_cpp_fd_redirection_disabled = True


@contextmanager
def quiet_llama_cpp():
    """Load a Llama without it touching std handles or printing C++ logs.

    Wrap the ``Llama(...)`` call in this. Lives here rather than in ``llm`` so
    that this module keeps its stdlib-only imports and stays runnable as a
    script.
    """
    _disable_llama_cpp_fd_redirection()

    old_stderr = sys.stderr
    sys.stderr = StringIO()
    try:
        yield
    finally:
        sys.stderr = old_stderr


def _get_llm():
    """Load the Llama model on first use, not at import time."""
    global _llm
    if _llm is None:
        from llama_cpp import Llama

        if not model_path.exists():
            raise ChunkingError(
                f"Model file not found at {model_path}. "
                "Set CLI_SUMMARISER_MODEL_PATH to point at a valid .gguf file, "
                "or download the default model into llama.cpp/models/."
            )

        with quiet_llama_cpp():
            _llm = Llama(model_path=str(model_path), vocab_only=True, verbose=False)

    return _llm


def token_count(text: str) -> int:
    return len(_get_llm().tokenize(text.encode("utf-8"), add_bos=False))


def _token_len(text: str) -> int:
    if text is None:
        return 0
    return token_count(text)


model_url = (
    f"http://127.0.0.1:{os.environ.get('CLI_SUMMARISER_PORT', '8080')}/models"
)


def _get_context_window_size(url: str = model_url):
    response = urllib.request.urlopen(url)
    json_output = response.read().decode("utf-8")  # Convert bytes to string

    n_ctx_s = re.search(r'"n_ctx"[^,]*', json_output)
    if n_ctx_s is None:
        raise ValueError(f"Could not find 'n_ctx' field in response: {json_output!r}")

    n_ctx = re.search(r"[0-9]+", n_ctx_s.group())
    if n_ctx is None:
        raise ValueError(f"Could not parse context size from: {n_ctx_s.group()!r}")
    # Assume each token  = 4 bytes
    # Assume context window is 80% of actual for faster inference (faster response)
    # Use sys.getsizeof() for the size in bytes when chunking
    return n_ctx.group()


# Assume that in english, each paragraph follows 1 rough topic/point/purpose
def _split_paragraph_structure(text: str):
    # Split by double new lines
    paragraphs = re.split(r"\n\s*\n", text)

    ret = []
    for para in paragraphs:
        para = para.strip()

        if not para:
            continue

        ret.append(para)

    if len(paragraphs) <= 1 and paragraphs:
        candidate = re.split(r"\n+", paragraphs[0])
        candidate = [p.strip() for p in candidate if p.strip()]
        if len(candidate) > 1:
            return candidate

    return ret


# Assume that in english, each paragraph follows 1 rough topic/point/purpose
def _split_sentence_or_by_token(paragraph: str, max_tokens: int):
    # Split after sentence-ending punctuation followed by whitespace and a
    # capital letter/digit/quote
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'\(])", paragraph)

    ret = []
    curr = ""
    # Tokenize each sentence exactly once; re-tokenising the running buffer on
    # every comparison in the original loop dominated cost for long text.
    curr_len = 0
    for sentence in sentences:
        sentence = sentence.strip()

        if not sentence:
            continue

        sentence_len = _token_len(sentence)
        # Too lazy to implement this lmao, honestly it's on the author if this happens
        if sentence_len >= max_tokens:
            raise ChunkingError("Wow this has absolutely no punctuation, gg I give up")

        if not curr:
            curr = sentence
            curr_len = sentence_len
        elif curr_len + sentence_len <= max_tokens:
            curr += " " + sentence
            curr_len += sentence_len
        else:
            ret.append(curr)
            curr = sentence
            curr_len = sentence_len

    if curr:
        ret.append(curr)

    return ret


def chunk_text(text: str) -> list[str]:
    max_tokens = int(_get_context_window_size(model_url))

    if not text or not text.strip():
        return []

    # Basic max char estimator
    paragraphs = _split_paragraph_structure(text)
    chunks: list[str] = []
    curr_chunk = ""

    if len(paragraphs) != 0:
        total_tokens = token_count(text)
        chars_per_token = len(text) / max(total_tokens, 1)
        max_tokens = min(3000, int(max_tokens * 0.75 / 4))
        max_chars = int(max_tokens * chars_per_token)
        overlap_text_num = int(max(20, min(150, 0.05 * max_chars)))
    else:
        raise ChunkingError("Chunking failed, pagraph chunk is empty")

    # Greedy context-maximising packing. Tokenising paragraphs is the expensive
    # step, so compute each paragraph's length once up front instead of
    # re-tokenising on every comparison inside the loop.
    paragraph_token_counts = [token_count(paragraph) for paragraph in paragraphs]

    curr_tokens = 0
    for paragraph, para_tokens in zip(paragraphs, paragraph_token_counts):
        if not curr_chunk:
            if para_tokens > max_tokens:
                chunks.extend(_split_sentence_or_by_token(paragraph, max_tokens))
                curr_chunk = ""
                curr_tokens = 0
            else:
                curr_chunk = paragraph
                curr_tokens = para_tokens
        elif curr_tokens + para_tokens <= max_tokens:
            curr_chunk += " " + paragraph
            curr_tokens += para_tokens
        else:
            chunks.append(curr_chunk)
            if para_tokens > max_tokens:
                chunks.extend(_split_sentence_or_by_token(paragraph, max_tokens))
                curr_chunk = ""
                curr_tokens = 0
            else:
                curr_chunk = paragraph
                curr_tokens = para_tokens

    # Add the last chunk
    if curr_chunk:
        chunks.append(curr_chunk)

    original_chunks = list(chunks)

    # Add overlap since each chunk is individually summarised and then reduced, needing the added context
    for i in range(1, len(chunks)):
        prev_chunk = original_chunks[i - 1]
        words = prev_chunk.split()
        overlap = " ".join(words[-overlap_text_num:])
        chunks[i] = overlap + " " + chunks[i]

    return chunks


if __name__ == "__main__":
    # text = input("What do you want to tokenize today? ")
    path = input("Path to text file: ").strip()
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    chunks = chunk_text(text)

    for i, chunk in enumerate(chunks):
        print(f"Chunk {i + 1}: {token_count(chunk)} tokens")
        print(chunk)
        print("*" * 75)

    print(f"\nTotal input tokens: {token_count(text)}")
    print(f"Number of chunks: {len(chunks)}\n")
    print(f"Len of input {len(text)}")

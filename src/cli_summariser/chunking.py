import os
import re
import sys
import urllib.request
from io import StringIO


class ChunkingError(RuntimeError):
    """Raised when chunking somehow goes horribly wrong"""


# Suppress C++ library output
old_stderr = sys.stderr
sys.stderr = StringIO()

from pathlib import Path

# Get the absolute path to the model, relative to this file
module_dir = Path(__file__).parent.parent.parent  # Navigate to project root
default_model_path = module_dir / "models/Llama-3.2-1B-Instruct-Q4_K_M.gguf"
model_path = Path(os.environ.get("CLI_SUMMARISER_MODEL_PATH", default_model_path))

_llm = None  # lazily initialized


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

        # Suppress C++ library output
        old_stderr = sys.stderr
        sys.stderr = StringIO()
        try:
            _llm = Llama(model_path=str(model_path), vocab_only=True, verbose=False)
        finally:
            sys.stderr = old_stderr

    return _llm


def token_count(text: str) -> int:
    return len(_get_llm().tokenize(text.encode("utf-8"), add_bos=False))


def _token_len(text: str) -> int:
    if text is None:
        return 0
    return token_count(text)


model_url = "http://127.0.0.1:8080/models"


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
    print(f"[CHUNKING DEBUG]: first 500 chars (repr): {text[:500]!r}")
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
            paragraphs = candidate

    return ret


# Assume that in english, each paragraph follows 1 rough topic/point/purpose
def _split_sentence_or_by_token(paragraph: str, max_tokens: int):
    # Split after sentence-ending punctuation followed by whitespace and a
    # capital letter/digit/quote
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'\(])", paragraph)

    ret = []
    curr = ""
    for sentence in sentences:
        sentence = sentence.strip()

        if not sentence:
            continue

        # Too lazy to implement this lmao, honestly it's on the author if this happens
        if _token_len(sentence) >= max_tokens:
            raise ChunkingError("Wow this has absolutely no punctuation, gg I give up")

        if not curr:
            curr = sentence
        elif _token_len(curr) + _token_len(sentence) <= max_tokens:
            curr += " " + sentence
        else:
            ret.append(curr)
            curr = sentence

    if curr:
        ret.append(curr)

    return ret


def chunk_text(text: str) -> list[str]:
    max_tokens = int(_get_context_window_size("http://127.0.0.1:8080/models"))

    if not text or not text.strip():
        return []

    print(f"[CHUNKING DEBUG]: {token_count(text=text)} tokens found")
    # Basic max char estimator
    paragraphs = _split_paragraph_structure(text)
    chunks: list[str] = []
    curr_chunk = ""

    print(f"[CHUNKING DEBUG]: {len(paragraphs)} paragraphs found")

    if len(paragraphs) != 0:
        total_tokens = token_count(text)
        chars_per_token = len(text) / max(total_tokens, 1)
        max_tokens = min(2000, int(max_tokens * 0.75 / 4))
        max_chars = int(max_tokens * chars_per_token)
        overlap_text_num = int(max(20, min(150, 0.05 * max_chars)))
    else:
        raise ChunkingError("Chunking failed, pagraph chunk is empty")

    # Greedily pack paragraphs for maximum context
    for paragraph in paragraphs:
        if not curr_chunk:
            if token_count(paragraph) > max_tokens:
                chunks.extend(_split_sentence_or_by_token(paragraph, max_tokens))
                curr_chunk = ""
            else:
                curr_chunk = paragraph
        elif token_count(paragraph) + token_count(curr_chunk) <= max_tokens:
            curr_chunk += " " + paragraph
        else:
            chunks.append(curr_chunk)
            if token_count(paragraph) > max_tokens:
                chunks.extend(_split_sentence_or_by_token(paragraph, max_tokens))
                curr_chunk = ""
            else:
                curr_chunk = paragraph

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
        print(
            f"[CHUNKING DEBUG]: chunk {i - 1} has {token_count(prev_chunk)} amount of tokens"
        )

    print(f"[CHUNKING DEBUG]: {len(chunks)} chunks found")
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

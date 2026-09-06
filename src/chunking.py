from llama_cpp import Llama
from io import StringIO
import sys
import urllib
import re

class ChunkingError(RuntimeError):
    """Raised when chunking somehow goes horribly wrong"""

# Suppress C++ library output
old_stderr = sys.stderr
sys.stderr = StringIO()

llm = Llama(model_path="../llama.cpp/models/gemma-4-E4B-it-Q4_K_M.gguf", vocab_only=True, verbose=False)
token_count = lambda text: len(llm.tokenize(text.encode("utf-8"), add_bos=False))
# text = input("What do you want to tokenize today?")
# print(token_count(text))

def _token_len(text: str) -> int:
    if text is None:
        return 0
    else:
        return token_count(text)

url = "http://127.0.0.1:8080/models"
def _get_context_window_size(url):
    response = urllib.request.urlopen(url)
    json_output = response.read().decode('utf-8')  # Convert bytes to string
    n_ctx_s = re.search(r'"n_ctx"[^,]*', json_output)
    n_ctx = re.search(r'[0-9]+', n_ctx_s.group())

    # Assume each token  = 4 bytes
    # Assume context window is 80% of actual for faster inference (faster response)
    # Use sys.getsizeof() for the size in bytes when chunking
    return n_ctx.group()

# Assume that in english, each paragraph follows 1 rough topic/point/purpose
def _split_paragraph_structure(text: str):
    # Split by double new lines
    paragraphs = re.split(r'\n\s*\n', text)

    ret = []
    for para in paragraphs:
        para = para.strip()

        if not para:
            continue

        ret.append(para)

    return ret

import urllib.request
from pathlib import Path
from typing import Union
from urllib.parse import urlparse
from pypdf import PdfReader
import re

url = "http://127.0.0.1:8081/models"
# llama serve -m models/gemma-4-E4B-it-Q4_K_M.gguf --port 8081 --host 127.0.0.1

def _get_context_window_size(url):
    response = urllib.request.urlopen(url)
    json_output = response.read().decode('utf-8')  # Convert bytes to string
    n_ctx_s = re.search(r'"n_ctx"[^,]*', json_output)
    n_ctx = re.search(r'[0-9]+', n_ctx_s.group())
    
    return n_ctx.group()

    
import urllib.request
from pathlib import Path
from typing import Optional, Union
from urllib.parse import urlparse
from pypdf import PdfReader

class TextExtractError(RuntimeError):
    """Raised when extraction fails."""

def extract_text():

def _is_url(source: str) -> bool:
    try: 
        parsed = urlparse(source)
        return parsed.scheme in ('http', 'https')
    except:
        return False

def _extract_from_url(url: str) -> str:
    try:
        text = urllib.request.urlopen(url)
    except urllib.error.HTTPError as e:
        raise TextExtractError(f"Failed to fetch {url}: {e}") from e
    except Exception as e:
        raise TextExtractError(f"Error retrieving {url}: {e}") from e

    if not text and not text.strip():
        raise TextExtractError("No content extracted from url")

    return text

# def _extract_from_pdf(pdf_path: Path) -> str:

# def _extract_from_text_file(file_path: Path) -> str:

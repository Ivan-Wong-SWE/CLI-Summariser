from pathlib import Path
from urllib.parse import urlparse

import requests
from pypdf import PdfReader


class TextExtractError(RuntimeError):
    """Raised when extraction fails."""


def extract_text(source: str | Path):
    if _is_url(str(source)):
        return _extract_from_url(str(source))

    source_path = Path(source)

    if not source_path.is_file():
        raise TextExtractError(f"Invalid file path: {source_path}")

    if source_path.suffix.lower() == ".pdf":
        return _extract_from_pdf(source_path)
    else:
        return _extract_from_text_file(source_path)


def _is_url(source: str) -> bool:
    try:
        parsed = urlparse(source)
        return parsed.scheme in ("http", "https")
    except (ValueError, AttributeError):
        return False


def _extract_from_url(url: str) -> str:
    from bs4 import BeautifulSoup

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
    }
    try:
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
        soup = BeautifulSoup(response.content, "html.parser")

        # Remove script and style tags
        for tag in soup(["script", "style", "nav", "footer"]):
            tag.decompose()

        # Get text
        text = soup.get_text(separator="\n", strip=True)
    except requests.RequestException as e:
        raise TextExtractError(f"Failed to fetch {url}: {e}") from e

    if not text:
        raise TextExtractError("No content was extracted from the URL")

    return text


def _extract_from_pdf(pdf_path: Path) -> str:
    try:
        reader = PdfReader(pdf_path)
        # Build with a list + str.join instead of repeated `text += ...` to
        # avoid quadratic string allocation over many pages.
        parts: list[str] = []
        for page in reader.pages:
            parts.append(page.extract_text() + "\n")
        text = "".join(parts)
    except Exception as e:
        raise TextExtractError(f"Error extracting text from {pdf_path}: {e}") from e

    if not text and not text.strip():
        raise TextExtractError("No content extracted from pdf")

    return text


def _extract_from_text_file(file_path: Path) -> str:
    try:
        text = file_path.read_text()
    except Exception as e:
        raise TextExtractError(f"Error extracting text from {file_path}: {e}") from e

    if not text and not text.strip():
        raise TextExtractError("No content extracted from text file")

    return text

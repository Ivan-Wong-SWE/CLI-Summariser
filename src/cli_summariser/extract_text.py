import urllib.request
from pathlib import Path
from urllib.parse import urlparse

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
    try:
        text = urllib.request.urlopen(url)
    except urllib.error.HTTPError as e:
        raise TextExtractError(f"Failed to fetch {url}: {e}") from e
    except Exception as e:
        raise TextExtractError(f"Error retrieving {url}: {e}") from e

    if not text and not text.strip():
        raise TextExtractError("No content extracted from url")

    return text


def _extract_from_pdf(pdf_path: Path) -> str:
    try:
        reader = PdfReader(pdf_path)
        text = ""
        for page in reader.pages:
            text += page.extract_text() + "n"
    except Exception as e:
        raise TextExtractError(f"Error extracting text from {pdf_path}: {e}") from e

    if not text and not text.strip():
        raise TextExtractError("No content extracted from pdf")

    return text


def _extract_from_text_file(file_path: Path) -> str:
    try:
        text = ""
        with open(file_path, "r") as file:
            for line in file:
                text += line
    except Exception as e:
        raise TextExtractError(f"Error extracting text from {file_path}: {e}") from e

    if not text and not text.strip():
        raise TextExtractError("No content extracted from text file")

    return text

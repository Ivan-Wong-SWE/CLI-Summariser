from requests import Session

from .chunking import ChunkingError, chunk_text
from .extract_text import TextExtractError, extract_text
from .llm import LlmError


class SummarizationError(RuntimeError):
    """Raised when summarization fails."""


def summarise(input: str, session: Session) -> str | None:
    try:
        text = extract_text(source=input)

        if not text:
            raise SummarizationError("No text extracted from input")

        chunks = chunk_text(text=text)

        if not chunks:
            raise SummarizationError("No chunks were found")

    except TextExtractError as e:
        raise SummarizationError(f"Text extraction failed: {e}") from e
    except ChunkingError as e:
        raise SummarizationError(f"Chunking failed: {e}") from e
    except LlmError as e:
        raise SummarizationError(f"LLM error: {e}") from e
    except Exception as e:
        raise SummarizationError(f"Summarization failed: {e}") from e

    return None
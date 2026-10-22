from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from requests import Session

from .chunking import ChunkingError, chunk_text, token_count
from .extract_text import TextExtractError, extract_text
from .llm import (
    MAX_PARALLEL_REQUESTS,
    REDUCE_COMBINE_TOKEN_LIMIT,
    LlmError,
    chunk_summarise,
    reduce_many_summaries,
)

# Wider fan-in than binary pairing when a single combine call won't fit
# everything: shrinks tree depth from ceil(log2(n)) to ceil(log_k(n)).
REDUCE_GROUP_SIZE = 4


class SummarisationError(RuntimeError):
    """Raised when summarization fails."""


@dataclass(frozen=True)
class SummaryResult:
    """Everything needed to persist and query a summary later.

    ``source`` and ``chunks`` used to be discarded once the summary was built,
    which made it impossible to answer questions about a stored summary or to
    look anything up in its text.

    ``chunks`` is a tuple so the result is genuinely immutable: a list here
    would still be mutable and would make ``hash(result)`` raise ``TypeError``
    despite ``frozen=True`` promising hashability.
    """

    source: str
    summary: str
    chunks: tuple[str, ...]


def _combined_token_count(summaries: list[str]) -> int:
    return token_count("\n\n".join(summaries))


def _merge_reduce(summaries: list[str], session: Session) -> str:
    if len(summaries) == 1:
        return summaries[0]

    if _combined_token_count(summaries) <= REDUCE_COMBINE_TOKEN_LIMIT:
        return reduce_many_summaries(summaries, session=session)

    groups = [
        summaries[i : i + REDUCE_GROUP_SIZE]
        for i in range(0, len(summaries), REDUCE_GROUP_SIZE)
    ]

    with ThreadPoolExecutor(max_workers=MAX_PARALLEL_REQUESTS) as executor:
        futures = [
            (
                executor.submit(reduce_many_summaries, group, session)
                if len(group) > 1
                else None
            )
            for group in groups
        ]
        reduced = [
            group[0] if future is None else future.result()
            for future, group in zip(futures, groups)
        ]

    return _merge_reduce(reduced, session)


def summarise(input: str, session: Session) -> SummaryResult:
    try:
        text = extract_text(source=input)

        if not text:
            raise SummarisationError("No text extracted from input")

        chunks = chunk_text(text=text)

        if not chunks:
            raise SummarisationError("No chunks were found")

        with ThreadPoolExecutor(max_workers=MAX_PARALLEL_REQUESTS) as executor:
            futures = [
                executor.submit(chunk_summarise, chunk, session) for chunk in chunks
            ]
            chunk_summaries = [f.result() for f in futures]

        if len(chunk_summaries) == 1:
            summary = chunk_summaries[0]
        else:
            summary = _merge_reduce(chunk_summaries, session)

        return SummaryResult(source=text, summary=summary, chunks=tuple(chunks))

    except TextExtractError as e:
        raise SummarisationError(f"Text extraction failed: {e}") from e
    except ChunkingError as e:
        raise SummarisationError(f"Chunking failed: {e}") from e
    except LlmError as e:
        raise SummarisationError(f"LLM error: {e}") from e
    except SummarisationError:
        # Raised above for "no text" / "no chunks". Without this pass-through
        # the broad handler below would re-wrap it, so the user would see
        # "Summarisation failed: No chunks were found" instead of the specific
        # reason.
        raise
    except Exception as e:
        raise SummarisationError(f"Summarisation failed: {e}") from e

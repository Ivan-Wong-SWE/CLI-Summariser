import logging
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from urllib.error import URLError

from requests import Session

from .chunking import (
    ChunkingError,
    _get_context_window_size,
    chunk_text,
    token_count,
)
from .extract_text import TextExtractError, extract_text
from .llm import (
    MAX_PARALLEL_REQUESTS,
    REDUCE_COMBINE_TOKEN_LIMIT,
    LlmError,
    chunk_summarise,
    reduce_many_summaries,
)

logger = logging.getLogger(__name__)

# Fan-in per reduce level. A group of one is passed through without an LLM
# call, so an odd leftover costs nothing. Depth falls from ceil(log2(n)) to
# ceil(log_k(n)) where k is the effective group size.
REDUCE_GROUP_SIZE = 4
MAX_REDUCE_GROUP_SIZE = 8
MAX_REDUCE_COMBINE_TOKENS = 6000


class SummarisationError(RuntimeError):
    """Raised when summarization fails."""


@dataclass(frozen=True)
class SummaryResult:
    """A finished summary and the source it was built from.

    ``source`` is the full extracted text. ``chunks`` is the same text split
    into the pieces that were sent to the model. It's a tuple so the result is
    hashable as ``frozen=True`` implies.
    """

    source: str
    summary: str
    chunks: tuple[str, ...]


def _combined_token_count(summaries: list[str]) -> int:
    return token_count("\n\n".join(summaries))


def _run_parallel(fn, items: list, session: Session) -> list[str]:
    """Run ``fn(item, session)`` across items, cancelling the rest on failure."""
    with ThreadPoolExecutor(max_workers=MAX_PARALLEL_REQUESTS) as executor:
        futures: list[Future] = [executor.submit(fn, item, session) for item in items]
        try:
            return [f.result() for f in futures]
        except BaseException:
            for f in futures:
                f.cancel()
            raise


def _resolve_combine_limit(context_tokens: int | None) -> int:
    if context_tokens is None:
        return REDUCE_COMBINE_TOKEN_LIMIT
    return min(
        MAX_REDUCE_COMBINE_TOKENS,
        max(REDUCE_COMBINE_TOKEN_LIMIT, int(context_tokens * 0.5) - 1500),
    )


def _safe_context_window_size() -> int | None:
    try:
        return int(_get_context_window_size())
    except (OSError, URLError, ValueError):
        return None


def _pack_reduce_groups(summaries: list[str], combine_limit: int) -> list[list[str]]:
    """Pack summaries into token-bounded groups, falling back to REDUCE_GROUP_SIZE."""
    groups: list[list[str]] = []
    current: list[str] = []
    for summary in summaries:
        candidate = [*current, summary]
        fits = _combined_token_count(candidate) <= combine_limit
        if current and (len(current) >= MAX_REDUCE_GROUP_SIZE or not fits):
            if len(current) == 1 and not fits:
                # Individual summaries exceed combine_limit; fall back to fixed fan-in.
                return [
                    summaries[i : i + REDUCE_GROUP_SIZE]
                    for i in range(0, len(summaries), REDUCE_GROUP_SIZE)
                ]
            groups.append(current)
            current = [summary]
        else:
            current = candidate

    if current:
        groups.append(current)
    return groups


def _merge_reduce(
    summaries: list[str],
    session: Session,
    *,
    source_tokens: int | None = None,
    context_tokens: int | None = None,
) -> str:
    if len(summaries) == 1:
        return summaries[0]

    combine_limit = _resolve_combine_limit(context_tokens)
    if _combined_token_count(summaries) <= combine_limit:
        return reduce_many_summaries(
            summaries,
            session,
            source_tokens=source_tokens,
            is_final=True,
            context_tokens=context_tokens,
        )

    groups = _pack_reduce_groups(summaries, combine_limit)

    # Only multi-item groups need an LLM call; singletons pass through.
    multi = [g for g in groups if len(g) > 1]

    def _reduce_intermediate(group: list[str], sess: Session) -> str:
        return reduce_many_summaries(
            group,
            sess,
            is_final=False,
            context_tokens=context_tokens,
        )

    reduced_multi = iter(_run_parallel(_reduce_intermediate, multi, session))
    reduced = [g[0] if len(g) == 1 else next(reduced_multi) for g in groups]

    # Guard against non-termination: if a reduce call returned text at least as
    # long as its input, the count may stop shrinking and recursion never ends.
    if len(reduced) >= len(summaries):
        raise SummarisationError(
            f"Reduce did not shrink the summary set ({len(summaries)} -> {len(reduced)})"
        )

    return _merge_reduce(
        reduced,
        session,
        source_tokens=source_tokens,
        context_tokens=context_tokens,
    )


def summarise(input: str, session: Session) -> SummaryResult:
    try:
        text = extract_text(source=input)

        if not text:
            raise SummarisationError("No text extracted from input")

        chunks = chunk_text(text=text)

        if not chunks:
            raise SummarisationError("No chunks were found")

        chunk_summaries = _run_parallel(chunk_summarise, chunks, session)

        if len(chunk_summaries) == 1:
            summary = chunk_summaries[0]
        else:
            summary = _merge_reduce(
                chunk_summaries,
                session,
                source_tokens=token_count(text),
                context_tokens=_safe_context_window_size(),
            )

        return SummaryResult(source=text, summary=summary, chunks=tuple(chunks))

    except TextExtractError as e:
        raise SummarisationError(f"Text extraction failed: {e}") from e
    except ChunkingError as e:
        raise SummarisationError(f"Chunking failed: {e}") from e
    except LlmError as e:
        raise SummarisationError(f"LLM error: {e}") from e
    except SummarisationError:
        raise
    except Exception as e:
        logger.exception("Unexpected error during summarisation")
        raise SummarisationError(f"Summarisation failed: {e}") from e

"""Answer a question about a stored summary.

This is the join point between the three pieces built so far: the store holds
the source text and the question/answer cache, ``retrieval`` narrows the
source down to the relevant chunks, and ``llm.answer_question`` asks the model
to answer from just that context.
"""

from __future__ import annotations

from requests import RequestException, Session

from .llm import answer_question
from .retrieval import (
    RETRIEVAL_MAX_BYTES,
    SEARCH_SLACK,
    RetrievalError,
    build_context,
    cache_key_for,
    retrieve_relevant_chunks,
)
from .store import Database, DatabaseError

__all__ = [
    "RETRIEVAL_MAX_BYTES",
    "SEARCH_SLACK",
    "DatabaseError",
    "QueryError",
    "ask",
    "build_context",
    "cache_key_for",
]


class QueryError(RuntimeError):
    """Raised when a stored question cannot be answered.

    This is the single error type ``ask()`` raises, so a caller can recover
    from any failure without enumerating them. Store, retrieval, transport and
    malformed-response failures are all wrapped, with the original exception
    chained as ``__cause__``.
    """


def ask(
    *,
    summary_id: int,
    question: str,
    db: Database | None = None,
    session: Session | None = None,
    chat_url: str = "http://localhost:8080/v1/chat/completions",
    max_bytes: int = RETRIEVAL_MAX_BYTES,
) -> str:
    """Answer ``question`` from the stored source, cached when possible.

    A cache hit returns straight from SQLite without touching the LLM; a miss
    retrieves the relevant chunks, calls the model once, and stores the answer.

    The cache key covers the stored source, the question, and the exact chunks
    retrieved, so a repeat question is free and a question whose retrieval
    changed recomputes rather than serving a stale answer.

    Raises:
        QueryError: the summary does not exist, no source text is stored for
            it, there is no live session to answer a cache miss, or the store
            or the LLM transport failed.
    """
    store = db or Database()

    try:
        row = store.get_summary(summary_id)
        if row is None:
            raise QueryError(f"No stored summary with id {summary_id}")

        chunks = store.get_chunks(summary_id)
        selected = retrieve_relevant_chunks(chunks, question, max_bytes=max_bytes)
        context = build_context(selected, row["summary"])
        key = cache_key_for(row["source_key"], question, context)

        cached = store.cached_answer(key)
        if cached is not None:
            return cached

        if session is None:
            raise QueryError("A live LLM session is required to answer this question")

        try:
            answer = answer_question(question, context, session, chat_url=chat_url)
        except (KeyError, ValueError) as exc:
            # A server error payload, a truncated reply or a non-JSON body all
            # land here. Callers get one error type instead of whichever
            # exception the response happened to trigger.
            raise QueryError(f"Malformed response from the LLM: {exc}") from exc

        store.cache_answer(key, summary_id, question, answer)
        return answer
    except QueryError:
        raise
    except (DatabaseError, RetrievalError) as exc:
        raise QueryError(str(exc)) from exc
    except RequestException as exc:
        raise QueryError(f"LLM request failed: {exc}") from exc

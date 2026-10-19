"""Pick the source chunks most relevant to a question, cheaply.

The stored source text is what the LLM sees when answering a question, but
sending the whole document is slow and blows the context window. This module
narrows it down to a handful of chunks before the call.

A linear scan over the chunks is used to find the best match. A binary search
would be faster on paper, but it is unsound here: the lexical-overlap score of
a chunk is not monotonic in ``chunk_order``, so a "move toward the higher
neighbour" search can march straight past the relevant chunk -- a spike at
index 40 in a 64-chunk document is missed entirely when the search starts at
31. The scan costs microseconds across the few hundred chunks a real document
produces, while the LLM call it feeds is orders of magnitude slower, so the
latency win comes from sending less text rather than from an O(log n) search.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from typing import Any

# Upper bound on how much source text goes to the LLM per question. Keeps a
# long document from exhausting the context window or slowing the call down.
RETRIEVAL_MAX_BYTES = 30_000

# How far to widen around the winning chunk, in each direction.
SEARCH_SLACK = 2

# Terms shorter than this carry no retrieval signal ("a", "is", "to"). Three
# characters is the floor so answer-bearing tokens like "ATP" or "DNA" survive.
_MIN_TERM_LENGTH = 3

# Deliberately no stopword list: a term present in every chunk adds the same
# constant to every score, so filtering "the"/"and" would cost code without
# changing which chunk wins.
#
# \w is Unicode-aware for str patterns, so accented text keeps its letters
# instead of being truncated to an ASCII prefix ("café" would otherwise become
# "caf", which then matches unrelated words).
_TOKEN_RE = re.compile(r"\w+")

# Chunk row keys as stored by store.source_chunks.
_CHUNK_TEXT = "chunk_text"
_CHUNK_ORDER = "chunk_order"
_BYTE_LENGTH = "byte_length"

# Chunk rows come straight out of SQLite and are handed to the LLM verbatim, so
# the caller must not mutate them. Kept as the same objects rather than copies
# to avoid duplicating potentially large source text on every question.


class RetrievalError(RuntimeError):
    """Raised when a question cannot be answered from the stored source."""


def question_terms(question: str) -> set[str]:
    """Significant, lowercased tokens of a question."""
    return {
        token.lower()
        for token in _TOKEN_RE.findall(question)
        if len(token) >= _MIN_TERM_LENGTH
    }


def _score(chunk_text: str, terms: set[str]) -> int:
    """How many of the question's terms appear in this chunk."""
    if not terms:
        return 0
    lowered = chunk_text.lower()
    return sum(1 for term in terms if term in lowered)


def _best_chunk_index(
    chunks: Sequence[dict[str, Any]],
    terms: set[str],
) -> int:
    """Index of the highest-scoring chunk; ties go to the earliest one.

    Scores every chunk rather than binary-searching: see the module docstring
    for why a binary search cannot be sound here.
    """
    best_index = 0
    best_score = -1
    for index, chunk in enumerate(chunks):
        score = _score(chunk[_CHUNK_TEXT], terms)
        if score > best_score:
            best_score, best_index = score, index
    return best_index


def retrieve_relevant_chunks(
    chunks: Sequence[dict[str, Any]],
    question: str,
    max_bytes: int = RETRIEVAL_MAX_BYTES,
) -> list[dict[str, Any]]:
    """Return the chunks most relevant to ``question``, best match first.

    Scores every chunk once to find the best match, then widens by
    ``SEARCH_SLACK`` on each side and keeps the run that fits in ``max_bytes``.
    The returned set never exceeds ``2 * SEARCH_SLACK + 1`` chunks, so the LLM
    call stays small no matter how long the source document is.
    """
    if not chunks:
        raise RetrievalError("No source text is stored for this summary")

    terms = question_terms(question)

    if len(chunks) == 1:
        return [chunks[0]]

    best_index = _best_chunk_index(chunks, terms)
    start = max(0, best_index - SEARCH_SLACK)
    end = min(len(chunks), best_index + SEARCH_SLACK + 1)

    # The best chunk first, then its neighbours. The three slices are disjoint
    # and together cover [start, end), so no dedupe is needed. They are taken
    # in index order rather than nearest-first: the best chunk leads, and the
    # rest arrive in document order, which reads better in the LLM prompt.
    neighbourhood = [chunks[best_index]]
    neighbourhood.extend(chunks[start:best_index])
    neighbourhood.extend(chunks[best_index + 1 : end])

    # Stop once the byte budget is spent, but always keep the best chunk so a
    # single oversized chunk still yields an answer.
    selected: list[dict[str, Any]] = []
    used = 0
    for chunk in neighbourhood:
        size = chunk[_BYTE_LENGTH]
        if selected and used + size > max_bytes:
            break
        selected.append(chunk)
        used += size

    return selected


def build_context(
    chunks: Sequence[dict[str, Any]],
    summary: str,
) -> str:
    """Assemble the context block sent to the LLM."""
    body = "\n\n".join(
        f"[{chunk[_CHUNK_ORDER]}] {chunk[_CHUNK_TEXT]}" for chunk in chunks
    )
    return f"SOURCE CONTEXT:\n{body}\n\nFINAL SUMMARY:\n{summary}"


def cache_key_for(source_key: str, question: str, context: str) -> str:
    """Stable key for a (source, question, retrieved context) triple.

    Hashing the context as well as the question means a change in which chunks
    were retrieved invalidates the cached answer, so the cache can never serve
    an answer computed against different evidence.

    Each field is length-prefixed so the key is unambiguous: a plain separator
    would let ``('a', 'b\\x00c', 'x')`` and ``('a\\x00b', 'c', 'x')`` hash the
    same, and a colliding cache key would silently serve the wrong answer.
    """
    context_digest = hashlib.sha256(context.encode("utf-8")).hexdigest()
    payload = b"".join(
        _length_prefixed(field)
        for field in (source_key, question.strip().lower(), context_digest)
    )
    return hashlib.sha256(payload).hexdigest()


def _length_prefixed(value: str) -> bytes:
    raw = value.encode("utf-8")
    return f"{len(raw)}:".encode("ascii") + raw

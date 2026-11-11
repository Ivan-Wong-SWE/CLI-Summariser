"""Opt-in wall-clock timings. Run with: pytest --run-perf test/performance

Nothing here asserts an elapsed time: shared runners are too noisy for that.
The numbers are for a human reading the output.
"""

import time
from unittest.mock import MagicMock, patch

import pytest

from cli_summariser import summariser
from cli_summariser.chunking import chunk_text

pytestmark = pytest.mark.perf


def test_chunking_a_large_document():
    text = "\n\n".join(
        f"Paragraph {i} discusses topic {i % 10} in some detail. " * 20
        for i in range(200)
    )

    with (
        patch("cli_summariser.chunking.token_count", lambda t: len(t.split())),
        patch(
            "cli_summariser.chunking._get_context_window_size", lambda url: "1000000"
        ),
    ):
        start = time.perf_counter()
        chunks = chunk_text(text)
        elapsed = time.perf_counter() - start

    print(f"\nchunking 200 paragraphs: {elapsed:.3f}s, {len(chunks)} chunks")
    assert chunks


def test_reduce_tree_with_a_mocked_model():
    summaries = [f"summary {i} " + "fact " * 40 for i in range(64)]

    with (
        patch.object(summariser, "token_count", lambda text: 10_000),
        patch.object(
            summariser,
            "reduce_many_summaries",
            lambda sums, session, **kwargs: " ".join(sums),
        ),
    ):
        start = time.perf_counter()
        result = summariser._merge_reduce(summaries, MagicMock())
        elapsed = time.perf_counter() - start

    print(f"\nreduce tree over 64 summaries: {elapsed * 1000:.1f}ms")
    assert result

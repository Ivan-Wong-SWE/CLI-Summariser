"""Performance regression tests: deterministic call-count and scaling properties.

No wall-clock assertions run in CI by default - they are too flaky on shared
runners. These tests pin the properties that keep the pipeline fast: tokenising
each paragraph once, a single linear retrieval pass, a 4-ary reduce tree, and a
query cache that spares the model a second call. Opt-in timings live in
test_timing_report.py behind --run-perf.
"""

from unittest.mock import MagicMock

from cli_summariser import retrieval, summariser
from cli_summariser.chunking import chunk_text
from cli_summariser.query import ask
from cli_summariser.store import Database


def _paragraphs(count):
    return "\n\n".join(
        f"Paragraph {i} discusses topic {i % 7} in some detail. " * 3
        for i in range(count)
    )


class TestChunkingCost:
    def test_each_paragraph_is_tokenised_once(self, monkeypatch):
        """Regression guard for the O(n^2) version that re-tokenised the
        running chunk on every comparison."""
        calls = []

        def counting_token_count(text):
            calls.append(text)
            return len(text.split())

        monkeypatch.setattr("cli_summariser.chunking.token_count", counting_token_count)
        monkeypatch.setattr(
            "cli_summariser.chunking._get_context_window_size", lambda url: "1000000"
        )

        chunks = chunk_text(_paragraphs(100))

        assert chunks
        # One call for the whole document plus one per paragraph.
        assert len(calls) == 101


class TestRetrievalCost:
    def test_every_chunk_is_scored_exactly_once(self, monkeypatch):
        """A single linear pass: no binary search, no repeated scoring."""
        chunks = [
            {
                "chunk_order": i,
                "chunk_text": f"filler chunk {i} about nothing",
                "token_count": 5,
                "byte_length": 30,
            }
            for i in range(256)
        ]
        chunks[200]["chunk_text"] = "the ATP answer lives here"

        real_score = retrieval._score
        probes = []

        def counting_score(text, terms):
            probes.append(text)
            return real_score(text, terms)

        monkeypatch.setattr(retrieval, "_score", counting_score)

        hits = retrieval.retrieve_relevant_chunks(chunks, "where is ATP made?")

        assert len(probes) == 256
        assert hits[0]["chunk_order"] == 200


class TestReduceCost:
    def test_a_wide_batch_uses_a_four_ary_tree_not_a_binary_one(self, monkeypatch):
        monkeypatch.setattr(summariser, "token_count", lambda text: 10_000)
        calls = []

        def fake_reduce(summaries, session, **kwargs):
            calls.append(list(summaries))
            return " ".join(summaries)

        monkeypatch.setattr(summariser, "reduce_many_summaries", fake_reduce)

        summariser._merge_reduce([f"s{i}" for i in range(16)], MagicMock())

        # 16 -> 4 groups of 4 (4 calls) -> 1 group of 4 (1 call). A binary
        # tree would need 15 calls.
        assert len(calls) == 5


class TestQueryCost:
    def test_repeated_questions_cost_one_model_call(self, tmp_path):
        db = Database()
        summary_id = db.save_summary(
            source_text="the source text",
            source_type="text",
            source_ref="ref",
            summary="the final summary",
            model="tiny",
            chunks=["the ATP answer lives in this chunk"],
        )
        session = MagicMock()
        session.post.return_value.json.return_value = {
            "choices": [{"message": {"content": "the answer"}}]
        }

        for _ in range(3):
            assert (
                ask(
                    summary_id=summary_id,
                    question="where is ATP made?",
                    db=db,
                    session=session,
                )
                == "the answer"
            )

        assert session.post.call_count == 1

import dataclasses
from unittest.mock import MagicMock

import pytest

from cli_summariser import summariser
from cli_summariser.summariser import SummarisationError, SummaryResult


@pytest.fixture
def session():
    return MagicMock()


def _stub_pipeline(
    monkeypatch, *, text="the source text", chunks=None, summary="the summary"
):
    """Replace the three externals ``summarise`` talks to."""
    produced = list(chunks) if chunks is not None else ["one chunk"]
    monkeypatch.setattr(summariser, "extract_text", lambda source: text)
    monkeypatch.setattr(summariser, "chunk_text", lambda text: produced)
    monkeypatch.setattr(summariser, "chunk_summarise", lambda chunk, session: summary)
    return produced


class TestSummariseReturnsEverythingNeededToPersist:
    def test_returns_source_summary_and_chunks(self, monkeypatch, session):
        """The source text and the chunks were previously discarded, which is
        the only thing stopping the CLI from storing what it summarised."""
        _stub_pipeline(monkeypatch, text="the source text")

        result = summariser.summarise(input="anything", session=session)

        assert isinstance(result, SummaryResult)
        assert result.source == "the source text"
        assert result.summary == "the summary"
        assert result.chunks == ("one chunk",)

    def test_chunks_carry_what_the_pipeline_produced(self, monkeypatch, session):
        _stub_pipeline(monkeypatch, chunks=["first", "second"])

        result = summariser.summarise(input="anything", session=session)

        assert result.chunks == ("first", "second")

    def test_result_is_immutable_and_hashable(self, monkeypatch, session):
        """A list here would stay mutable and make hash() raise despite
        frozen=True promising hashability."""
        _stub_pipeline(monkeypatch)

        result = summariser.summarise(input="anything", session=session)

        assert isinstance(result.chunks, tuple)
        with pytest.raises(dataclasses.FrozenInstanceError):
            result.summary = "mutated"
        assert isinstance(hash(result), int)

    def test_single_chunk_short_circuits_the_reduce(self, monkeypatch, session):
        _stub_pipeline(monkeypatch, chunks=["only"], summary="lone summary")
        reduce_spy = MagicMock()
        monkeypatch.setattr(summariser, "_merge_reduce", reduce_spy)

        result = summariser.summarise(input="anything", session=session)

        assert result.summary == "lone summary"
        reduce_spy.assert_not_called()

    def test_multiple_chunks_go_through_the_reduce(self, monkeypatch, session):
        _stub_pipeline(monkeypatch, chunks=["a", "b", "c"], summary="chunk summary")
        monkeypatch.setattr(
            summariser,
            "_merge_reduce",
            lambda summaries, session, **kwargs: "merged summary",
        )

        result = summariser.summarise(input="anything", session=session)

        assert result.summary == "merged summary"


class TestSummariseErrors:
    def test_wraps_extraction_failures(self, monkeypatch, session):
        def boom(source):
            raise summariser.TextExtractError("bad path")

        monkeypatch.setattr(summariser, "extract_text", boom)

        with pytest.raises(SummarisationError, match="Text extraction failed"):
            summariser.summarise(input="anything", session=session)

    def test_rejects_empty_extracted_text(self, monkeypatch, session):
        _stub_pipeline(monkeypatch, text="")

        with pytest.raises(SummarisationError, match="No text extracted"):
            summariser.summarise(input="anything", session=session)

    def test_wraps_chunking_failures(self, monkeypatch, session):
        _stub_pipeline(monkeypatch)
        monkeypatch.setattr(
            summariser,
            "chunk_text",
            lambda text: (_ for _ in ()).throw(
                summariser.ChunkingError("no punctuation")
            ),
        )

        with pytest.raises(SummarisationError, match="Chunking failed"):
            summariser.summarise(input="anything", session=session)

    def test_rejects_an_empty_chunk_list(self, monkeypatch, session):
        _stub_pipeline(monkeypatch, chunks=[])

        with pytest.raises(SummarisationError, match="No chunks were found"):
            summariser.summarise(input="anything", session=session)

    def test_wraps_llm_failures(self, monkeypatch, session):
        _stub_pipeline(monkeypatch)
        monkeypatch.setattr(
            summariser,
            "chunk_summarise",
            lambda chunk, session: (_ for _ in ()).throw(
                summariser.LlmError("server down")
            ),
        )

        with pytest.raises(SummarisationError, match="LLM error"):
            summariser.summarise(input="anything", session=session)

    def test_wraps_unexpected_failures(self, monkeypatch, session):
        _stub_pipeline(monkeypatch)
        monkeypatch.setattr(
            summariser,
            "chunk_summarise",
            lambda chunk, session: (_ for _ in ()).throw(RuntimeError("boom")),
        )

        with pytest.raises(SummarisationError, match="Summarisation failed"):
            summariser.summarise(input="anything", session=session)


class TestErrorMessagesAreNotDoubleWrapped:
    """The specific errors raised inside the try must survive intact.

    Without an ``except SummarisationError: raise`` pass-through, the broad
    handler catches them and the user sees the generic wrapper instead of the
    actual reason. ``pytest.raises(match=...)`` only does substring matching,
    so these assert the whole message.
    """

    def test_no_chunks_reports_only_its_own_reason(self, monkeypatch, session):
        _stub_pipeline(monkeypatch, chunks=[])

        with pytest.raises(SummarisationError) as excinfo:
            summariser.summarise(input="anything", session=session)

        assert str(excinfo.value) == "No chunks were found"

    def test_no_text_reports_only_its_own_reason(self, monkeypatch, session):
        _stub_pipeline(monkeypatch, text="")

        with pytest.raises(SummarisationError) as excinfo:
            summariser.summarise(input="anything", session=session)

        assert str(excinfo.value) == "No text extracted from input"


class TestChunksAreADefensiveCopy:
    def test_mutating_the_pipeline_list_does_not_change_the_result(
        self, monkeypatch, session
    ):
        """``chunk_text`` hands back a list; the result must not alias it.

        The list mutated below is the very one ``chunk_text`` returns, so an
        implementation that stored the list instead of a tuple would fail.
        """
        produced = ["first", "second"]
        monkeypatch.setattr(
            summariser, "extract_text", lambda source: "the source text"
        )
        monkeypatch.setattr(summariser, "chunk_text", lambda text: produced)
        monkeypatch.setattr(
            summariser, "chunk_summarise", lambda chunk, session: "the summary"
        )

        result = summariser.summarise(input="anything", session=session)
        produced.append("third")

        assert result.chunks == ("first", "second")


class TestMergeReduce:
    def test_a_single_summary_short_circuits_the_reduce(self, monkeypatch):
        reduce_spy = MagicMock()
        monkeypatch.setattr(summariser, "reduce_many_summaries", reduce_spy)

        assert summariser._merge_reduce(["only summary"], MagicMock()) == "only summary"
        reduce_spy.assert_not_called()

    def test_an_under_limit_batch_is_reduced_in_one_call(self, monkeypatch):
        monkeypatch.setattr(summariser, "token_count", lambda text: 10)
        reduce_spy = MagicMock(return_value="merged summary")
        monkeypatch.setattr(summariser, "reduce_many_summaries", reduce_spy)

        assert summariser._merge_reduce(["a", "b"], MagicMock()) == "merged summary"
        reduce_spy.assert_called_once()

    def test_an_over_limit_batch_is_grouped_and_reduced_in_a_tree(self, monkeypatch):
        """9 summaries over the combine limit fan in by REDUCE_GROUP_SIZE:
        groups of 4, 4, 1, then a single group of 3."""
        monkeypatch.setattr(summariser, "token_count", lambda text: 10_000)
        calls: list[list[str]] = []

        def fake_reduce(summaries, session, **kwargs):
            calls.append(list(summaries))
            return " ".join(summaries)

        monkeypatch.setattr(summariser, "reduce_many_summaries", fake_reduce)

        result = summariser._merge_reduce([f"s{i}" for i in range(9)], MagicMock())

        assert [len(call) for call in calls] == [4, 4, 3]
        assert result == " ".join(f"s{i}" for i in range(9))

    def test_token_packed_groups_respect_combine_limit_and_propagate_is_final(
        self, monkeypatch
    ):
        monkeypatch.setattr(summariser, "token_count", lambda text: len(text.split()))
        recorded: list[tuple[list[str], bool, int | None, int | None]] = []

        def fake_reduce(
            summaries,
            session,
            *,
            source_tokens=None,
            is_final=True,
            context_tokens=None,
            **kwargs,
        ):
            recorded.append((list(summaries), is_final, source_tokens, context_tokens))
            return "s"

        monkeypatch.setattr(summariser, "reduce_many_summaries", fake_reduce)
        # 5 summaries of 600 words each -> 3000 tokens > 1500 combine limit,
        # so 2+2+1 -> [s, s, s] -> final merge of 3.
        items = [" ".join(["w"] * 600) for _ in range(5)]
        result = summariser._merge_reduce(
            items, MagicMock(), source_tokens=10_000, context_tokens=4_096
        )

        assert result == "s"
        assert [r[1] for r in recorded] == [False, False, True]
        assert recorded[-1][2] == 10_000
        assert recorded[-1][3] == 4_096

    def test_resolve_combine_limit_scales_with_context_tokens(self):
        assert (
            summariser._resolve_combine_limit(None)
            == summariser.REDUCE_COMBINE_TOKEN_LIMIT
        )
        assert (
            summariser._resolve_combine_limit(131_072)
            == summariser.MAX_REDUCE_COMBINE_TOKENS
        )
        assert (
            summariser._resolve_combine_limit(4_096)
            == summariser.REDUCE_COMBINE_TOKEN_LIMIT
        )

    def test_safe_context_window_size_returns_int_and_handles_errors(self, monkeypatch):
        monkeypatch.setattr(summariser, "_get_context_window_size", lambda: "8192")
        assert summariser._safe_context_window_size() == 8192

        def boom():
            raise OSError("no server")

        monkeypatch.setattr(summariser, "_get_context_window_size", boom)
        assert summariser._safe_context_window_size() is None

    def test_merge_reduce_raises_when_group_count_does_not_shrink(self, monkeypatch):
        monkeypatch.setattr(summariser, "token_count", lambda text: 10_000)
        monkeypatch.setattr(
            summariser,
            "_pack_reduce_groups",
            lambda summaries, limit: [[s] for s in summaries],
        )

        with pytest.raises(SummarisationError, match="Reduce did not shrink"):
            summariser._merge_reduce(["a", "b"], MagicMock())

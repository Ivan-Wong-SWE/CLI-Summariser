import pytest

from cli_summariser import retrieval
from cli_summariser.retrieval import (
    SEARCH_SLACK,
    RetrievalError,
    build_context,
    cache_key_for,
    question_terms,
    retrieve_relevant_chunks,
)


@pytest.fixture
def chunks():
    """Four chunks, each ~40 bytes, with a clear best match for 'ATP'."""
    return [
        {
            "chunk_order": 0,
            "chunk_text": "mitochondria are the powerhouse of the cell",
            "token_count": 10,
            "byte_length": 42,
        },
        {
            "chunk_order": 1,
            "chunk_text": "the mitochondria produce ATP energy",
            "token_count": 8,
            "byte_length": 37,
        },
        {
            "chunk_order": 2,
            "chunk_text": "ribosomes build proteins from amino acids",
            "token_count": 8,
            "byte_length": 40,
        },
        {
            "chunk_order": 3,
            "chunk_text": "ATP energy powers the mitochondria",
            "token_count": 8,
            "byte_length": 36,
        },
    ]


class TestQuestionTerms:
    def test_extracts_significant_lower_case_terms(self):
        assert question_terms("Where is ATP produced?") == {"where", "atp", "produced"}

    def test_keeps_three_letter_terms_that_carry_the_answer(self):
        """'ATP' is three characters; a higher floor would drop the very token
        the question is about."""
        assert question_terms("what is ATP?") == {"what", "atp"}

    def test_drops_short_words_and_punctuation(self):
        assert question_terms("a an is of to 12 x!") == set()

    def test_splits_contractions_into_plain_tokens(self):
        assert question_terms("it's ATP") == {"atp"}

    def test_keeps_accented_letters_intact(self):
        """A non-ASCII question must not be truncated to an ASCII prefix, which
        would then match unrelated words."""
        assert question_terms("café ATP") == {"café", "atp"}

    def test_deduplicates_repeated_terms(self):
        assert question_terms("ATP atp Atp") == {"atp"}

    def test_empty_question_has_no_terms(self):
        assert question_terms("") == set()


def _many_chunks(count: int, answer_at: int) -> list[dict]:
    chunks = [
        {
            "chunk_order": i,
            "chunk_text": f"filler chunk number {i} about nothing in particular",
            "token_count": 10,
            "byte_length": 50,
        }
        for i in range(count)
    ]
    chunks[answer_at]["chunk_text"] = "the ATP answer lives in this chunk"
    return chunks


class TestRetrieveRelevantChunks:
    def test_finds_the_best_scoring_chunk(self, chunks):
        hits = retrieve_relevant_chunks(chunks, "where is ATP produced?")
        assert hits[0]["chunk_order"] in {1, 3}

    def test_expands_to_adjacent_chunks_within_budget(self, chunks):
        hits = retrieve_relevant_chunks(chunks, "ATP", max_bytes=200)
        assert len(hits) >= 2

    def test_respects_a_small_byte_budget(self, chunks):
        """The best chunk is always kept, so the total may exceed the budget by
        at most one chunk's worth of bytes."""
        hits = retrieve_relevant_chunks(chunks, "ATP", max_bytes=50)
        total = sum(c["byte_length"] for c in hits)
        assert total <= 50 + max(c["byte_length"] for c in hits)

    def test_keeps_the_best_chunk_even_when_it_alone_exceeds_the_budget(self, chunks):
        """A budget below the best chunk's size must not return nothing."""
        hits = retrieve_relevant_chunks(chunks, "ATP", max_bytes=10)
        assert len(hits) == 1
        assert hits[0]["chunk_order"] in {1, 3}

    def test_zero_budget_still_returns_the_best_chunk(self, chunks):
        hits = retrieve_relevant_chunks(chunks, "ATP", max_bytes=0)
        assert len(hits) == 1

    def test_breaks_ties_toward_the_earliest_chunk(self):
        """Two chunks match equally; the first one must win. A 'latest wins'
        implementation (>=) would return the second."""
        tied = [
            {
                "chunk_order": 0,
                "chunk_text": "ATP here",
                "token_count": 2,
                "byte_length": 8,
            },
            {
                "chunk_order": 1,
                "chunk_text": "ATP there",
                "token_count": 2,
                "byte_length": 9,
            },
        ]
        hits = retrieve_relevant_chunks(tied, "where is ATP?")
        assert hits[0]["chunk_order"] == 0

    def test_question_with_no_significant_terms_falls_back_to_the_first_chunk(self):
        """An empty or punctuation-only question scores nothing anywhere, so
        retrieval must still return a usable chunk rather than fail."""
        chunks = [
            {
                "chunk_order": 0,
                "chunk_text": "first",
                "token_count": 1,
                "byte_length": 5,
            },
            {
                "chunk_order": 1,
                "chunk_text": "second",
                "token_count": 1,
                "byte_length": 6,
            },
        ]
        for question in ("", "!!!", "a an is"):
            hits = retrieve_relevant_chunks(chunks, question)
            assert hits[0]["chunk_order"] == 0, f"no fallback for {question!r}"

    def test_single_chunk_short_circuits_the_search(self):
        only = [
            {
                "chunk_order": 0,
                "chunk_text": "only one",
                "token_count": 3,
                "byte_length": 8,
            }
        ]
        assert retrieve_relevant_chunks(only, "anything") == only

    def test_empty_chunk_list_raises(self):
        with pytest.raises(RetrievalError, match="No source text"):
            retrieve_relevant_chunks([], "question")

    def test_never_returns_more_than_the_slack_window(self):
        many = _many_chunks(64, answer_at=40)
        hits = retrieve_relevant_chunks(many, "where is ATP made?")
        assert hits[0]["chunk_order"] == 40
        assert len(hits) <= 2 * SEARCH_SLACK + 1

    def test_probes_every_chunk_so_none_is_missed(self, monkeypatch):
        """Regression guard for the old binary-search implementation, which
        hill-climbed toward the higher neighbour and marched past the relevant
        chunk (a spike at index 40 was missed from a start at index 31)."""
        many = _many_chunks(64, answer_at=40)
        real_score = retrieval._score
        probes: list[str] = []

        def counting_score(text, terms):
            probes.append(text)
            return real_score(text, terms)

        monkeypatch.setattr(retrieval, "_score", counting_score)
        hits = retrieve_relevant_chunks(many, "where is ATP made?")

        assert len(probes) == len(many), "every chunk must be scored exactly once"
        assert hits[0]["chunk_order"] == 40

    def test_finds_a_relevant_chunk_anywhere_in_the_document(self):
        """The best match must be found regardless of where it sits, including
        positions a midpoint-first binary search would step over."""
        for answer_at in (0, 1, 7, 31, 32, 40, 62, 63):
            many = _many_chunks(64, answer_at=answer_at)
            hits = retrieve_relevant_chunks(many, "where is ATP made?")
            assert hits[0]["chunk_order"] == answer_at, f"missed index {answer_at}"


class TestBuildContext:
    def test_includes_the_source_and_the_summary(self):
        context = build_context(
            chunks=[{"chunk_order": 0, "chunk_text": "body"}],
            summary="the final summary",
        )
        assert "body" in context
        assert "the final summary" in context


class TestCacheKey:
    def test_is_stable_for_identical_inputs(self):
        assert cache_key_for("src", "what is ATP?", "ctx") == cache_key_for(
            "src", "what is ATP?", "ctx"
        )

    def test_is_sensitive_to_the_question(self):
        assert cache_key_for("src", "what is ATP?", "ctx") != cache_key_for(
            "src", "what is ATP", "ctx"
        )

    def test_is_sensitive_to_the_source(self):
        assert cache_key_for("src", "what is ATP?", "ctx") != cache_key_for(
            "other", "what is ATP?", "ctx"
        )

    def test_is_sensitive_to_the_context(self):
        assert cache_key_for("src", "q", "ctx") != cache_key_for("src", "q", "other")

    def test_cannot_collide_across_field_boundaries(self):
        """A separator-joined key would let these two different triples hash
        identically, silently serving a cached answer for the wrong question."""
        assert cache_key_for("a", "b\x00c", "ctx") != cache_key_for(
            "a\x00b", "c", "ctx"
        )

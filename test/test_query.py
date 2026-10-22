from unittest.mock import MagicMock

import pytest
import requests

from cli_summariser import llm, query
from cli_summariser.store import Database

CHAT_URL = "http://localhost:8080/v1/chat/completions"

QUESTION = "where is ATP made?"


def _session_returning(content):
    session = MagicMock()
    session.post.return_value.json.return_value = {
        "choices": [{"message": {"content": content}}]
    }
    return session


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setenv("CLI_SUMMARISER_DB_PATH", str(tmp_path / "s.db"))
    store = Database()
    summary_id = store.save_summary(
        source_text="the source text",
        source_type="text",
        source_ref="ref",
        summary="the final summary",
        model="tiny",
        chunks=["chunk zero", "the ATP answer lives in chunk one", "chunk two"],
    )
    return store, summary_id


def _ask_kwargs(store, summary_id, question=QUESTION):
    return {
        "summary_id": summary_id,
        "question": question,
        "db": store,
    }


class TestAnswerQuestion:
    def test_posts_the_context_and_returns_the_content(self):
        session = _session_returning("ATP is made in the mitochondria")

        answer = query.answer_question(
            "where is ATP made?", "SOURCE CONTEXT:\n...", session
        )

        assert answer == "ATP is made in the mitochondria"
        assert session.post.call_args.args[0] == CHAT_URL

    def test_sends_the_expected_payload(self):
        session = _session_returning("answer")

        query.answer_question("where is ATP made?", "the context", session)

        payload = session.post.call_args.kwargs["json"]
        assert payload["messages"][0] == {
            "role": "system",
            "content": llm.QA_SYSTEM_ROLE_PROMPT,
        }
        assert payload["messages"][1] == {
            "role": "user",
            "content": llm.QA_PROMPT_TEMPLATE.format(
                context="the context", question="where is ATP made?"
            ),
        }
        assert payload["temperature"] == 0.1
        assert payload["max_tokens"] == 300

    def test_uses_a_custom_chat_url(self):
        session = _session_returning("x")

        query.answer_question("q", "ctx", session, chat_url="http://other:1/chat")

        assert session.post.call_args.args[0] == "http://other:1/chat"

    def test_raises_key_error_on_a_malformed_response(self):
        session = MagicMock()
        session.post.return_value.json.return_value = {"error": "nope"}

        with pytest.raises(KeyError):
            query.answer_question("q", "ctx", session)

    def test_propagates_transport_errors(self):
        session = MagicMock()
        session.post.side_effect = ConnectionError("server unreachable")

        with pytest.raises(ConnectionError):
            query.answer_question("q", "ctx", session)


class TestAsk:
    def test_answers_from_the_retrieved_source(self, db):
        store, summary_id = db
        session = _session_returning("the answer")

        answer = query.ask(session=session, **_ask_kwargs(store, summary_id))

        assert answer == "the answer"
        # The retrieved context, not the whole document, went to the LLM.
        sent = session.post.call_args.kwargs["json"]["messages"][1]["content"]
        assert "chunk one" in sent
        assert "the final summary" in sent

    def test_honours_the_max_bytes_budget(self, db):
        """A budget smaller than the best chunk must still send exactly that
        chunk, proving max_bytes is plumbed through rather than ignored."""
        store, summary_id = db
        session = _session_returning("the answer")

        query.ask(session=session, max_bytes=1, **_ask_kwargs(store, summary_id))

        sent = session.post.call_args.kwargs["json"]["messages"][1]["content"]
        assert sent.count("[") == 1

    def test_a_cache_hit_needs_no_session(self, db):
        """The no-session guard must only apply to a miss; a hit is served from
        SQLite and must succeed without a live server."""
        store, summary_id = db
        kwargs = _ask_kwargs(store, summary_id)
        assert query.ask(session=_session_returning("the answer"), **kwargs)

        assert query.ask(session=None, **kwargs) == "the answer"

    def test_cache_hit_returns_without_calling_the_llm(self, db):
        store, summary_id = db
        kwargs = _ask_kwargs(store, summary_id)
        assert query.ask(session=_session_returning("the answer"), **kwargs)

        # A session that fails loudly if the LLM is called at all.
        dead = MagicMock()
        dead.post.side_effect = AssertionError("the LLM was called on a cache hit")

        assert query.ask(session=dead, **kwargs) == "the answer"
        dead.post.assert_not_called()

    def test_a_miss_is_cached_so_the_next_identical_question_is_free(self, db):
        store, summary_id = db
        session = _session_returning("the answer")
        kwargs = _ask_kwargs(store, summary_id)

        assert query.ask(session=session, **kwargs) == "the answer"
        assert query.ask(session=session, **kwargs) == "the answer"
        assert session.post.call_count == 1

    def test_a_different_question_is_not_served_from_the_cache(self, db):
        """The cache key covers the question, so a new question costs a call."""
        store, summary_id = db
        session = _session_returning("the answer")

        assert query.ask(session=session, **_ask_kwargs(store, summary_id))
        assert query.ask(
            session=session,
            **_ask_kwargs(store, summary_id, question="what powers the cell?"),
        )
        assert session.post.call_count == 2

    def test_two_summaries_never_share_a_cached_answer(self, db):
        """Each summary has its own source key, so their caches are disjoint
        even for an identical question."""
        store, first_id = db
        second_id = store.save_summary(
            source_text="a different document",
            source_type="text",
            source_ref="other ref",
            summary="another summary",
            model="tiny",
            chunks=["unrelated content"],
        )
        session = _session_returning("the answer")

        assert query.ask(session=session, **_ask_kwargs(store, first_id))
        assert query.ask(session=session, **_ask_kwargs(store, second_id))
        assert session.post.call_count == 2

    def test_raises_when_the_summary_does_not_exist(self, db):
        store, _ = db
        with pytest.raises(query.QueryError, match="No stored summary with id 999"):
            query.ask(
                summary_id=999,
                question=QUESTION,
                db=store,
                session=_session_returning("x"),
            )

    def test_raises_when_there_is_no_live_session(self, db):
        store, summary_id = db
        with pytest.raises(query.QueryError, match="live LLM session"):
            query.ask(session=None, **_ask_kwargs(store, summary_id))

    def test_wraps_store_errors_in_query_error(self, db, monkeypatch):
        store, summary_id = db

        def boom(_summary_id):
            raise query.DatabaseError("disk gone")

        monkeypatch.setattr(store, "get_summary", boom)

        with pytest.raises(query.QueryError, match="disk gone") as excinfo:
            query.ask(session=_session_returning("x"), **_ask_kwargs(store, summary_id))

        # The original error stays reachable for debugging.
        assert isinstance(excinfo.value.__cause__, query.DatabaseError)

    def test_wraps_retrieval_errors_in_query_error(self, db, monkeypatch):
        store, summary_id = db
        monkeypatch.setattr(store, "get_chunks", lambda _summary_id: [])

        with pytest.raises(query.QueryError, match="No source text"):
            query.ask(session=_session_returning("x"), **_ask_kwargs(store, summary_id))

    def test_wraps_transport_errors_in_query_error(self, db):
        store, summary_id = db
        session = MagicMock()
        # The real transport failure type the LLM layer raises, not the builtin.
        session.post.side_effect = requests.ConnectionError("server unreachable")

        with pytest.raises(query.QueryError, match="LLM request failed") as excinfo:
            query.ask(session=session, **_ask_kwargs(store, summary_id))

        assert isinstance(excinfo.value.__cause__, requests.ConnectionError)

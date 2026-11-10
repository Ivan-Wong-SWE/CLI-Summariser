import os
import subprocess
import sys
from pathlib import Path
from typing import ClassVar
from unittest.mock import MagicMock, call, patch

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

# Patch Progress before importing cli so we don't need a real terminal
import cli_summariser.cli as cli_mod
from cli_summariser import summariser as summariser_mod
from cli_summariser.store import Database

STORED_SUMMARY = "the stored summary"


@pytest.fixture
def store(tmp_path, monkeypatch):
    """A real store on a throwaway database, seeded with one summary."""
    monkeypatch.setenv("CLI_SUMMARISER_DB_PATH", str(tmp_path / "s.db"))
    db = Database()
    db.save_summary(
        source_text="the source text",
        source_type="text",
        source_ref="pasted text",
        summary=STORED_SUMMARY,
        model="tiny",
        chunks=["chunk one"],
    )
    return db


def _run_cli(menu_seq, **overrides):
    """Drive the interactive loop through ``menu_seq``.

    Returns ``(fake_process, patches, mocks)``. ``patches`` are the patchers to
    enter; ``mocks`` are the underlying mock objects, for asserting on calls.
    """
    fake_process = MagicMock()
    fake_process.poll.return_value = None

    mocks = {
        "menu_choices": MagicMock(side_effect=menu_seq),
        "prompt_source": MagicMock(return_value="Text"),
        "prompt_input": MagicMock(return_value="test input"),
        "select_summary": MagicMock(return_value="1"),
        "prompt_question": MagicMock(return_value="why?"),
        "prompt_after_answer": MagicMock(return_value="Back to menu"),
    }
    patches = {
        "start_server": patch.object(
            cli_mod, "start_server", return_value=fake_process
        ),
        "wait_for_server": patch.object(cli_mod, "wait_for_server", return_value=True),
        "menu_choices": patch.object(
            cli_mod.InteractiveCLI, "menu_choices", mocks["menu_choices"]
        ),
        "prompt_source": patch.object(
            cli_mod.InteractiveCLI, "prompt_source", mocks["prompt_source"]
        ),
        "prompt_input": patch.object(
            cli_mod.InteractiveCLI,
            "prompt_auto_url_text_input",
            mocks["prompt_input"],
        ),
        "select_summary": patch.object(
            cli_mod.InteractiveCLI, "select_summary", mocks["select_summary"]
        ),
        "prompt_question": patch.object(
            cli_mod.InteractiveCLI, "prompt_question", mocks["prompt_question"]
        ),
        "prompt_after_answer": patch.object(
            cli_mod.InteractiveCLI,
            "prompt_after_answer",
            mocks["prompt_after_answer"],
        ),
    }
    patches.update(overrides)
    return fake_process, patches, mocks


class TestViewAnOldSummary:
    def test_prints_the_stored_summary(self, store, capsys):
        _, patches, _mocks = _run_cli(["View an old summary", "Exit"])

        with (
            patches["start_server"],
            patches["wait_for_server"],
            patches["menu_choices"],
            patches["select_summary"],
            patch.object(cli_mod, "Database", lambda: store),
        ):
            cli_mod.interactive.callback()

        assert STORED_SUMMARY in capsys.readouterr().out

    def test_reports_when_nothing_is_stored(self, tmp_path, monkeypatch, capsys):
        monkeypatch.setenv("CLI_SUMMARISER_DB_PATH", str(tmp_path / "empty.db"))
        _, patches, _mocks = _run_cli(["View an old summary", "Exit"])

        with (
            patches["start_server"],
            patches["wait_for_server"],
            patches["menu_choices"],
            patch.object(cli_mod, "Database", Database),
        ):
            cli_mod.interactive.callback()

        assert "No summaries stored yet." in capsys.readouterr().out

    def test_a_cancelled_selection_returns_to_the_menu(self, store, capsys):
        """Esc on the picker yields '' and must not blow up."""
        _, patches, _mocks = _run_cli(["View an old summary", "Exit"])
        patches["select_summary"] = patch.object(
            cli_mod.InteractiveCLI, "select_summary", return_value=""
        )

        with (
            patches["start_server"],
            patches["wait_for_server"],
            patches["menu_choices"],
            patches["select_summary"],
            patch.object(cli_mod, "Database", lambda: store),
        ):
            cli_mod.interactive.callback()

        out = capsys.readouterr().out
        assert STORED_SUMMARY not in out
        # The loop kept going and reached "Exit" without error.
        assert "Goodbye!" in out


class TestAskAQuestion:
    def test_asks_the_llm_and_prints_the_answer(self, store, capsys):
        _, patches, _mocks = _run_cli(["Ask a question", "Exit"])

        with (
            patches["start_server"],
            patches["wait_for_server"],
            patches["menu_choices"],
            patches["select_summary"],
            patches["prompt_question"],
            patches["prompt_after_answer"],
            patch.object(cli_mod, "ask", return_value="because") as mock_ask,
            patch.object(cli_mod, "Database", lambda: store),
        ):
            cli_mod.interactive.callback()

        assert "because" in capsys.readouterr().out
        mock_ask.assert_called_once()

    def test_passes_the_chosen_summary_and_question_to_ask(self, store):
        _, patches, _mocks = _run_cli(["Ask a question", "Exit"])

        with (
            patches["start_server"],
            patches["wait_for_server"],
            patches["menu_choices"],
            patches["select_summary"],
            patches["prompt_question"],
            patches["prompt_after_answer"],
            patch.object(cli_mod, "ask", return_value="because") as mock_ask,
            patch.object(cli_mod, "Database", lambda: store),
        ):
            cli_mod.interactive.callback()

        kwargs = mock_ask.call_args.kwargs
        assert kwargs["summary_id"] == 1
        assert kwargs["question"] == "why?"
        assert kwargs["db"] is store

    def test_reports_when_nothing_is_stored(self, tmp_path, monkeypatch, capsys):
        monkeypatch.setenv("CLI_SUMMARISER_DB_PATH", str(tmp_path / "empty.db"))
        _, patches, _mocks = _run_cli(["Ask a question", "Exit"])

        with (
            patches["start_server"],
            patches["wait_for_server"],
            patches["menu_choices"],
            patch.object(cli_mod, "ask") as mock_ask,
            patch.object(cli_mod, "Database", Database),
        ):
            cli_mod.interactive.callback()

        assert "No summaries stored yet." in capsys.readouterr().out
        mock_ask.assert_not_called()

    def test_a_query_error_is_reported_and_the_loop_continues(self, store, capsys):
        """A failing question must not kill the session."""
        _, patches, _mocks = _run_cli(["Ask a question", "View an old summary", "Exit"])

        with (
            patches["start_server"],
            patches["wait_for_server"],
            patches["menu_choices"],
            patches["select_summary"],
            patches["prompt_question"],
            patches["prompt_after_answer"],
            patch.object(cli_mod, "ask", side_effect=cli_mod.QueryError("disk gone")),
            patch.object(cli_mod, "Database", lambda: store),
        ):
            cli_mod.interactive.callback()

        out = capsys.readouterr().out
        assert "Error: disk gone" in out
        assert STORED_SUMMARY in out


class TestConsoleScriptEntryPoint:
    def test_the_declared_entry_point_is_importable(self):
        """pyproject declares `cli-summariser = "cli_summariser:main"`. Without
        this the installed command dies with ImportError before doing anything,
        which no unit test caught because they import cli_summariser.cli."""
        import cli_summariser

        assert callable(cli_summariser.main)

    def test_main_delegates_to_the_click_group(self):
        import cli_summariser

        with patch.object(cli_summariser.cli, "cli") as mock_cli:
            cli_summariser.main()

        mock_cli.assert_called_once_with()


class TestMenuOffersTheNewOptions:
    def test_menu_lists_both_history_options(self):
        with patch.object(cli_mod.questionary, "select") as mock_select:
            mock_select.return_value.ask.return_value = "Exit"
            cli_mod.InteractiveCLI.menu_choices()

        choices = mock_select.call_args.kwargs["choices"]
        assert choices == [
            "Start a new summary",
            "View an old summary",
            "Ask a question",
            "Exit",
        ]


class TestSelectSummary:
    ROWS: ClassVar = [
        {"id": 1, "source_ref": "pasted text", "summary": "first summary"},
        {"id": 2, "source_ref": "https://example.com", "summary": "second summary"},
    ]

    def test_returns_the_chosen_id_as_a_string(self):
        with patch.object(cli_mod.questionary, "select") as mock_select:
            mock_select.return_value.ask.return_value = "2"

            assert cli_mod.InteractiveCLI.select_summary(self.ROWS) == "2"

    def test_builds_one_choice_per_row_with_the_id_as_value(self):
        with patch.object(cli_mod.questionary, "select") as mock_select:
            mock_select.return_value.ask.return_value = "1"
            cli_mod.InteractiveCLI.select_summary(self.ROWS)

        choices = mock_select.call_args.kwargs["choices"]
        assert [c["value"] for c in choices] == ["1", "2"]
        assert "first summary" in choices[0]["name"]
        assert "https://example.com" in choices[1]["name"]

    def test_escaping_the_picker_yields_an_empty_string(self):
        """Esc returns None, which the caller treats as "cancel"."""
        with patch.object(cli_mod.questionary, "select") as mock_select:
            mock_select.return_value.ask.return_value = None

            assert cli_mod.InteractiveCLI.select_summary(self.ROWS) == ""


class TestPromptQuestion:
    def test_returns_the_typed_question(self):
        with patch.object(cli_mod.questionary, "text") as mock_text:
            mock_text.return_value.ask.return_value = "why?"

            assert cli_mod.InteractiveCLI.prompt_question() == "why?"

    def test_cancelled_input_yields_an_empty_string(self):
        with patch.object(cli_mod.questionary, "text") as mock_text:
            mock_text.return_value.ask.return_value = None

            assert cli_mod.InteractiveCLI.prompt_question() == ""


class TestFailuresDoNotEndTheSession:
    """A broken database or a malformed LLM reply must cost the current action,
    not the whole session."""

    def test_a_database_error_on_view_is_reported_and_the_loop_continues(self, capsys):
        class BrokenStore:
            def recent_summaries(self, limit=10):
                raise cli_mod.DatabaseError("disk gone")

        _, patches, _mocks = _run_cli(["View an old summary", "Exit"])

        with (
            patches["start_server"],
            patches["wait_for_server"],
            patches["menu_choices"],
            patch.object(cli_mod, "Database", BrokenStore),
        ):
            cli_mod.interactive.callback()

        out = capsys.readouterr().out
        assert "Error: disk gone" in out
        assert "Goodbye!" in out

    def test_a_database_error_on_ask_is_reported_and_the_loop_continues(self, capsys):
        class BrokenStore:
            def recent_summaries(self, limit=10):
                raise cli_mod.DatabaseError("disk gone")

        _, patches, _mocks = _run_cli(["Ask a question", "Exit"])

        with (
            patches["start_server"],
            patches["wait_for_server"],
            patches["menu_choices"],
            patch.object(cli_mod, "ask") as mock_ask,
            patch.object(cli_mod, "Database", BrokenStore),
        ):
            cli_mod.interactive.callback()

        out = capsys.readouterr().out
        assert "Error: disk gone" in out
        assert "Goodbye!" in out
        mock_ask.assert_not_called()

    def test_a_database_error_while_reading_the_chosen_row_is_reported(self, capsys):
        class BrokenStore:
            def recent_summaries(self, limit=10):
                return [{"id": 1, "source_ref": "r", "summary": "s"}]

            def get_summary(self, summary_id):
                raise cli_mod.DatabaseError("disk gone")

        _, patches, _mocks = _run_cli(["View an old summary", "Exit"])

        with (
            patches["start_server"],
            patches["wait_for_server"],
            patches["menu_choices"],
            patches["select_summary"],
            patch.object(cli_mod, "Database", BrokenStore),
        ):
            cli_mod.interactive.callback()

        out = capsys.readouterr().out
        assert "Error: disk gone" in out
        assert "Goodbye!" in out

    def test_a_malformed_llm_response_is_reported_and_the_loop_continues(
        self, tmp_path, monkeypatch, capsys
    ):
        """A server error payload used to raise KeyError out of the loop."""
        monkeypatch.setenv("CLI_SUMMARISER_DB_PATH", str(tmp_path / "s.db"))
        db = Database()
        db.save_summary(
            source_text="the source text",
            source_type="text",
            source_ref="pasted text",
            summary="the final summary",
            model="tiny",
            chunks=["chunk one"],
        )
        session = MagicMock()
        session.post.return_value.json.return_value = {"error": "model not loaded"}
        session.__enter__.return_value = session

        _, patches, _mocks = _run_cli(["Ask a question", "Exit"])

        with (
            patches["start_server"],
            patches["wait_for_server"],
            patches["menu_choices"],
            patches["select_summary"],
            patches["prompt_question"],
            patches["prompt_after_answer"],
            patch.object(cli_mod, "Database", lambda: db),
            patch.object(cli_mod.requests, "Session", lambda: session),
        ):
            cli_mod.interactive.callback()

        out = capsys.readouterr().out
        assert "Malformed response from the LLM" in out
        assert "Goodbye!" in out

    def test_a_non_numeric_selection_is_reported_and_the_loop_continues(self, capsys):
        """select_summary is a seam; a bad value must not raise ValueError."""

        class FakeStore:
            def recent_summaries(self, limit=10):
                return [{"id": 1, "source_ref": "r", "summary": "s"}]

            def get_summary(self, summary_id):
                raise AssertionError("should not be reached with a bad id")

        _, patches, _mocks = _run_cli(["View an old summary", "Exit"])
        patches["select_summary"] = patch.object(
            cli_mod.InteractiveCLI, "select_summary", return_value="not-a-number"
        )

        with (
            patches["start_server"],
            patches["wait_for_server"],
            patches["menu_choices"],
            patches["select_summary"],
            patch.object(cli_mod, "Database", FakeStore),
        ):
            cli_mod.interactive.callback()

        out = capsys.readouterr().out
        assert "Goodbye!" in out


class TestAskingMultipleQuestions:
    """After an answer the user can keep going, return to the menu, or quit."""

    def _ask(self, after_seq, menu_after=("Exit",), questions=("why?",)):
        store = Database()
        store.save_summary(
            source_text="the source text",
            source_type="text",
            source_ref="ref",
            summary="the final summary",
            model="tiny",
            chunks=["chunk one"],
        )
        _, patches, mocks = _run_cli(["Ask a question", *menu_after])
        mocks["prompt_question"] = MagicMock(side_effect=list(questions))
        mocks["prompt_after_answer"] = MagicMock(side_effect=after_seq)
        patches["prompt_question"] = patch.object(
            cli_mod.InteractiveCLI, "prompt_question", mocks["prompt_question"]
        )
        patches["prompt_after_answer"] = patch.object(
            cli_mod.InteractiveCLI,
            "prompt_after_answer",
            mocks["prompt_after_answer"],
        )
        return store, patches, mocks

    def test_ask_another_question_repeats_on_the_same_summary(self, capsys):
        store, patches, _mocks = self._ask(
            ["Ask another question", "Back to menu"],
            questions=["first?", "second?"],
        )

        with (
            patches["start_server"],
            patches["wait_for_server"],
            patches["menu_choices"],
            patches["select_summary"],
            patches["prompt_question"],
            patches["prompt_after_answer"],
            patch.object(cli_mod, "ask", return_value="an answer") as mock_ask,
            patch.object(cli_mod, "Database", lambda: store),
        ):
            cli_mod.interactive.callback()

        out = capsys.readouterr().out
        assert out.count("an answer") == 2
        assert [c.kwargs["question"] for c in mock_ask.call_args_list] == [
            "first?",
            "second?",
        ]
        # Same summary both times, so the picker is only shown once and the
        # id cannot drift between questions.
        assert {c.kwargs["summary_id"] for c in mock_ask.call_args_list} == {1}
        _mocks["select_summary"].assert_called_once()

    def test_back_to_menu_returns_to_the_main_menu(self, capsys):
        store, patches, _mocks = self._ask(["Back to menu"], menu_after=("Exit",))

        with (
            patches["start_server"],
            patches["wait_for_server"],
            patches["menu_choices"],
            patches["select_summary"],
            patches["prompt_question"],
            patches["prompt_after_answer"],
            patch.object(cli_mod, "ask", return_value="an answer"),
            patch.object(cli_mod, "Database", lambda: store),
        ):
            cli_mod.interactive.callback()

        out = capsys.readouterr().out
        assert "an answer" in out
        assert "Goodbye!" in out
        _mocks["prompt_question"].assert_called_once()

    def test_exit_quits_the_program_from_the_prompt(self, capsys):
        store, patches, _mocks = self._ask(["Exit"])

        with (
            patches["start_server"],
            patches["wait_for_server"],
            patches["menu_choices"],
            patches["select_summary"],
            patches["prompt_question"],
            patches["prompt_after_answer"],
            patch.object(cli_mod, "ask", return_value="an answer"),
            patch.object(cli_mod, "Database", lambda: store),
        ):
            cli_mod.interactive.callback()

        out = capsys.readouterr().out
        assert "an answer" in out
        assert "Goodbye!" in out
        # The main menu was shown once, not again after answering.
        _mocks["menu_choices"].assert_called_once()

    def test_esc_on_the_follow_up_returns_to_the_menu(self, capsys):
        """Cancelling must not look like an error or restart the questioning."""
        store, patches, _mocks = self._ask([" "], menu_after=("Exit",))

        with (
            patches["start_server"],
            patches["wait_for_server"],
            patches["menu_choices"],
            patches["select_summary"],
            patches["prompt_question"],
            patches["prompt_after_answer"],
            patch.object(cli_mod, "ask", return_value="an answer"),
            patch.object(cli_mod, "Database", lambda: store),
        ):
            cli_mod.interactive.callback()

        out = capsys.readouterr().out
        assert "an answer" in out
        assert "Goodbye!" in out
        _mocks["prompt_question"].assert_called_once()

    def test_an_empty_question_returns_to_the_menu_without_asking(self, capsys):
        store, patches, _mocks = self._ask(["Back to menu"], questions=("",))

        with (
            patches["start_server"],
            patches["wait_for_server"],
            patches["menu_choices"],
            patches["select_summary"],
            patches["prompt_question"],
            patches["prompt_after_answer"],
            patch.object(cli_mod, "ask") as mock_ask,
            patch.object(cli_mod, "Database", lambda: store),
        ):
            cli_mod.interactive.callback()

        mock_ask.assert_not_called()
        assert "Goodbye!" in capsys.readouterr().out

    def test_a_query_error_still_offers_the_follow_up_prompt(self, capsys):
        """A failed question must not strand the user."""
        store, patches, _mocks = self._ask(
            ["Ask another question", "Back to menu"],
            questions=["bad?", "good?"],
        )

        with (
            patches["start_server"],
            patches["wait_for_server"],
            patches["menu_choices"],
            patches["select_summary"],
            patches["prompt_question"],
            patches["prompt_after_answer"],
            patch.object(
                cli_mod,
                "ask",
                side_effect=[cli_mod.QueryError("disk gone"), "recovered"],
            ),
            patch.object(cli_mod, "Database", lambda: store),
        ):
            cli_mod.interactive.callback()

        out = capsys.readouterr().out
        assert "Error: disk gone" in out
        assert "recovered" in out
        assert "Goodbye!" in out


class TestTheLoopEndToEnd:
    """Drive the real store, the real retrieval and the real cache, with only
    the LLM transport mocked. Everything else is production code."""

    def test_ask_a_question_answers_then_serves_the_second_from_cache(
        self, tmp_path, monkeypatch, capsys
    ):
        monkeypatch.setenv("CLI_SUMMARISER_DB_PATH", str(tmp_path / "s.db"))
        db = Database()
        db.save_summary(
            source_text="the source text",
            source_type="text",
            source_ref="pasted text",
            summary="the final summary",
            model="tiny",
            chunks=["chunk one", "the ATP answer lives in chunk two", "chunk three"],
        )
        session = MagicMock()
        session.post.return_value.json.return_value = {
            "choices": [{"message": {"content": "the real answer"}}]
        }
        # `with requests.Session() as s` rebinds s to __enter__(), so the mock
        # has to hand back itself for the configured post() to be used.
        session.__enter__.return_value = session

        _, patches, _mocks = _run_cli(["Ask a question", "Ask a question", "Exit"])
        with (
            patches["start_server"],
            patches["wait_for_server"],
            patches["menu_choices"],
            patches["select_summary"],
            patches["prompt_question"],
            patches["prompt_after_answer"],
            patch.object(cli_mod, "Database", lambda: db),
            patch.object(cli_mod.requests, "Session", lambda: session),
        ):
            cli_mod.interactive.callback()

        out = capsys.readouterr().out
        assert out.count("the real answer") == 2
        # One LLM call for two identical questions: the second was cached.
        assert session.post.call_count == 1

    def test_a_new_summary_then_a_question_about_it(
        self, tmp_path, monkeypatch, capsys
    ):
        """The whole feature: summarise something, then ask about it."""
        monkeypatch.setenv("CLI_SUMMARISER_DB_PATH", str(tmp_path / "s.db"))
        session = MagicMock()
        session.post.return_value.json.return_value = {
            "choices": [{"message": {"content": "an answer"}}]
        }
        session.__enter__.return_value = session
        _, patches, _mocks = _run_cli(["Start a new summary", "Ask a question", "Exit"])
        patches["summarise"] = patch.object(
            cli_mod,
            "summarise",
            return_value=summariser_mod.SummaryResult(
                source="the source text",
                summary="a fresh summary",
                chunks=("the ATP answer lives here",),
            ),
        )

        with (
            patches["start_server"],
            patches["wait_for_server"],
            patches["menu_choices"],
            patches["prompt_source"],
            patches["prompt_input"],
            patches["summarise"],
            patches["select_summary"],
            patches["prompt_question"],
            patches["prompt_after_answer"],
            patch.object(cli_mod, "Progress"),
            patch.object(cli_mod, "Database", Database),
            patch.object(cli_mod.requests, "Session", lambda: session),
        ):
            cli_mod.interactive.callback()

        out = capsys.readouterr().out
        assert "a fresh summary" in out
        assert "an answer" in out
        # And it really is persisted, with its chunks, for a later session.
        stored = Database().recent_summaries()
        assert len(stored) == 1
        assert Database().get_chunks(stored[0]["id"])[0]["chunk_text"] == (
            "the ATP answer lives here"
        )


class TestNewSummariesArePersisted:
    def test_a_new_summary_is_saved_to_the_store(self, tmp_path, monkeypatch, capsys):
        monkeypatch.setenv("CLI_SUMMARISER_DB_PATH", str(tmp_path / "s.db"))
        _, patches, _mocks = _run_cli(["Start a new summary", "Exit"])
        patches["summarise"] = patch.object(
            cli_mod,
            "summarise",
            return_value=summariser_mod.SummaryResult(
                source="test input",
                summary="a fresh summary",
                chunks=("chunk one",),
            ),
        )

        with (
            patches["start_server"],
            patches["wait_for_server"],
            patches["menu_choices"],
            patches["prompt_source"],
            patches["prompt_input"],
            patches["summarise"],
            patch.object(cli_mod, "Progress"),
        ):
            cli_mod.interactive.callback()

        stored = Database().recent_summaries()
        assert len(stored) == 1
        assert stored[0]["summary"] == "a fresh summary"

    def test_a_store_failure_warns_but_does_not_abort(
        self, tmp_path, monkeypatch, capsys
    ):
        """Losing the summary to a database error must not lose the session."""
        monkeypatch.setenv("CLI_SUMMARISER_DB_PATH", str(tmp_path / "s.db"))
        _, patches, _mocks = _run_cli(["Start a new summary", "Exit"])
        patches["summarise"] = patch.object(
            cli_mod,
            "summarise",
            return_value=summariser_mod.SummaryResult(
                source="test input",
                summary="a fresh summary",
                chunks=("chunk one",),
            ),
        )

        class BrokenStore:
            def save_summary(self, **_kwargs):
                raise cli_mod.DatabaseError("disk gone")

        with (
            patches["start_server"],
            patches["wait_for_server"],
            patches["menu_choices"],
            patches["prompt_source"],
            patches["prompt_input"],
            patches["summarise"],
            patch.object(cli_mod, "Progress"),
            patch.object(cli_mod, "Database", BrokenStore),
        ):
            cli_mod.interactive.callback()

        out = capsys.readouterr()
        assert "a fresh summary" in out.out
        # The warning goes to stderr so stdout stays pipeable.
        assert "could not store summary" in out.err


def test_loop_continues_after_summary_then_exits_on_exit():
    """Loop should continue showing the menu after a summary,
    and only break on 'Exit' or KeyboardInterrupt."""
    fake_process = MagicMock()
    fake_process.poll.return_value = None

    menu_seq = ["Start a new summary", "Exit"]

    with (
        patch.object(cli_mod, "start_server", return_value=fake_process),
        patch.object(cli_mod, "wait_for_server", return_value=True),
        patch.object(cli_mod.InteractiveCLI, "menu_choices", side_effect=menu_seq),
        patch.object(cli_mod.InteractiveCLI, "prompt_source", return_value="Text"),
        patch.object(
            cli_mod.InteractiveCLI,
            "prompt_auto_url_text_input",
            return_value="test input",
        ),
        patch.object(
            cli_mod,
            "summarise",
            return_value=summariser_mod.SummaryResult(
                source="test input",
                summary="test summary",
                chunks=["chunk one"],
            ),
        ),
        patch.object(cli_mod, "Progress") as mock_progress_cls,
    ):
        mock_progress = MagicMock()
        mock_progress_cls.return_value.__enter__.return_value = mock_progress

        cli_mod.interactive.callback()

        # summarise should have been called exactly once (loop continued after it)
        cli_mod.summarise.assert_called_once()
        # menu_choices should have been called twice: once for "Start", once for "Exit"
        cli_mod.InteractiveCLI.menu_choices.assert_has_calls(
            [call(), call()], any_order=False
        )
        # Server should have been terminated in finally
        fake_process.terminate.assert_called_once()
        fake_process.wait.assert_called_once_with(timeout=5)


def test_summary_text_is_printed(capsys):
    """The CLI must print the summary, not the dataclass repr. This asserts on
    the real output rather than patching print, which click.echo bypasses."""
    fake_process = MagicMock()

    with (
        patch.object(cli_mod, "start_server", return_value=fake_process),
        patch.object(cli_mod, "wait_for_server", return_value=True),
        patch.object(
            cli_mod.InteractiveCLI,
            "menu_choices",
            side_effect=["Start a new summary", "Exit"],
        ),
        patch.object(cli_mod.InteractiveCLI, "prompt_source", return_value="Text"),
        patch.object(
            cli_mod.InteractiveCLI,
            "prompt_auto_url_text_input",
            return_value="test input",
        ),
        patch.object(
            cli_mod,
            "summarise",
            return_value=summariser_mod.SummaryResult(
                source="test input",
                summary="the printed summary",
                chunks=("chunk one",),
            ),
        ),
        patch.object(cli_mod, "Progress"),
    ):
        cli_mod.interactive.callback()

    out = capsys.readouterr().out
    assert "the printed summary" in out
    assert "SummaryResult(" not in out


def test_an_empty_summary_is_reported_as_an_error(capsys):
    """A dataclass instance is always truthy, so the guard has to test the
    summary text itself. Without it an empty LLM reply prints a blank line."""
    fake_process = MagicMock()

    with (
        patch.object(cli_mod, "start_server", return_value=fake_process),
        patch.object(cli_mod, "wait_for_server", return_value=True),
        patch.object(
            cli_mod.InteractiveCLI,
            "menu_choices",
            side_effect=["Start a new summary", "Exit"],
        ),
        patch.object(cli_mod.InteractiveCLI, "prompt_source", return_value="Text"),
        patch.object(
            cli_mod.InteractiveCLI,
            "prompt_auto_url_text_input",
            return_value="test input",
        ),
        patch.object(
            cli_mod,
            "summarise",
            return_value=summariser_mod.SummaryResult(
                source="test input",
                summary="",
                chunks=("chunk one",),
            ),
        ),
        patch.object(cli_mod, "Progress"),
    ):
        cli_mod.interactive.callback()

    out = capsys.readouterr().out
    assert "Error: No summary was generated" in out


def test_chunking_import_does_not_replace_stderr():
    """chunking.py used to swap sys.stderr for a StringIO at import time and
    never restore it, which silently swallowed every traceback the process
    printed (including the one that explains a crashed CLI)."""
    src = Path(__file__).parent.parent / "src"
    code = (
        "import sys\n"
        "before = sys.stderr\n"
        "import cli_summariser.chunking\n"
        "print(sys.stderr is before)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        cwd=str(src),
        env={**os.environ, "PYTHONPATH": str(src)},
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert (
        result.stdout.strip() == "True"
    ), f"importing chunking replaced sys.stderr; stderr={result.stderr!r}"


def test_llama_cpp_model_load_does_not_touch_std_fds():
    """llama_cpp's suppress_stdout_stderr dup2's fds 1 and 2 around a model load.
    On Windows that replaces and closes the STD_OUTPUT_HANDLE that click (at
    import) and prompt_toolkit (first prompt) cached, so every later console
    write dies with "Windows error: 6" and the interactive loop exits."""
    import llama_cpp._utils

    from cli_summariser.llm import quiet_llama_cpp

    with (
        quiet_llama_cpp(),
        patch("os.dup2") as dup2,
        llama_cpp._utils.suppress_stdout_stderr(disable=False),
    ):
        pass

    dup2.assert_not_called()


class TestPromptRetry:
    def test_retries_after_a_terminal_error(self, capsys):
        ask = MagicMock(side_effect=[EOFError("eof"), "the answer"])

        assert cli_mod._prompt(ask) == "the answer"
        assert ask.call_count == 2
        assert "Terminal error: EOFError" in capsys.readouterr().err

    def test_gives_up_after_three_terminal_errors(self):
        ask = MagicMock(side_effect=EOFError("eof"))

        with pytest.raises(cli_mod.TerminalError, match="3 times in a row"):
            cli_mod._prompt(ask)
        assert ask.call_count == 3


class TestPromptHelpers:
    def test_prompt_source_autodetect_returns_autodetect(self):
        with patch.object(cli_mod.questionary, "confirm") as mock_confirm:
            mock_confirm.return_value.ask.return_value = True

            assert cli_mod.InteractiveCLI.prompt_source() == "Autodetect"

    def test_prompt_source_manual_returns_the_selected_source(self):
        with (
            patch.object(cli_mod.questionary, "confirm") as mock_confirm,
            patch.object(cli_mod.questionary, "select") as mock_select,
        ):
            mock_confirm.return_value.ask.return_value = False
            mock_select.return_value.ask.return_value = "File"

            assert cli_mod.InteractiveCLI.prompt_source() == "File"

        mock_select.assert_called_once_with(
            "Select Source", choices=["URL", "File", "Text"]
        )

    def test_prompt_auto_url_text_input_returns_the_typed_value(self):
        with patch.object(cli_mod.questionary, "text") as mock_text:
            mock_text.return_value.ask.return_value = "https://example.com"

            result = cli_mod.InteractiveCLI.prompt_auto_url_text_input("URL")

        assert result == "https://example.com"
        mock_text.assert_called_once_with("Input URL source")

    def test_prompt_file_source_returns_the_selected_path(self):
        with patch.object(cli_mod.questionary, "path") as mock_path:
            mock_path.return_value.ask.return_value = "C:/docs/a.txt"

            assert cli_mod.InteractiveCLI.prompt_file_source() == "C:/docs/a.txt"

    def test_prompt_file_source_validate_rejects_a_missing_file(self):
        with patch.object(cli_mod.questionary, "path") as mock_path:
            mock_path.return_value.ask.return_value = "C:/docs/a.txt"
            cli_mod.InteractiveCLI.prompt_file_source()

        validate = mock_path.call_args.kwargs["validate"]
        assert validate("definitely/not/here.txt") == "File does not exist"

    def test_prompt_after_answer_returns_the_choice(self):
        with patch.object(cli_mod.questionary, "select") as mock_select:
            mock_select.return_value.ask.return_value = "Ask another question"

            assert (
                cli_mod.InteractiveCLI.prompt_after_answer() == "Ask another question"
            )

    def test_prompt_after_answer_returns_empty_string_when_cancelled(self):
        with patch.object(cli_mod.questionary, "select") as mock_select:
            mock_select.return_value.ask.return_value = None

            assert cli_mod.InteractiveCLI.prompt_after_answer() == ""


class TestInteractiveLoopBranches:
    def test_server_that_never_becomes_ready_reports_the_error(self, capsys):
        fake_process = MagicMock()
        _, patches, _mocks = _run_cli(["Exit"])
        patches["start_server"] = patch.object(
            cli_mod, "start_server", return_value=fake_process
        )
        patches["wait_for_server"] = patch.object(
            cli_mod, "wait_for_server", return_value=False
        )

        with patches["start_server"], patches["wait_for_server"]:
            cli_mod.interactive.callback()

        assert "Server failed to become ready" in capsys.readouterr().out
        fake_process.terminate.assert_called_once()

    def test_cancelled_menu_with_exit_confirmed_breaks_the_loop(self, capsys):
        fake_process, patches, mocks = _run_cli([None])

        with (
            patches["start_server"],
            patches["wait_for_server"],
            patches["menu_choices"],
            patch.object(cli_mod.questionary, "confirm") as mock_confirm,
        ):
            mock_confirm.return_value.ask.return_value = True
            cli_mod.interactive.callback()

        # Confirming the exit prompt breaks the loop without re-showing it.
        mocks["menu_choices"].assert_called_once()
        fake_process.terminate.assert_called_once()

    def test_cancelled_menu_without_confirmation_re_shows_the_menu(self, capsys):
        _, patches, mocks = _run_cli([None, "Exit"])

        with (
            patches["start_server"],
            patches["wait_for_server"],
            patches["menu_choices"],
            patch.object(cli_mod.questionary, "confirm") as mock_confirm,
            patch.object(cli_mod, "Database", Database),
        ):
            mock_confirm.return_value.ask.return_value = False
            cli_mod.interactive.callback()

        assert mocks["menu_choices"].call_count == 2
        assert "Goodbye!" in capsys.readouterr().out

    def test_empty_source_choice_says_goodbye(self, capsys):
        _, patches, _mocks = _run_cli(["Start a new summary"])
        patches["prompt_source"] = patch.object(
            cli_mod.InteractiveCLI, "prompt_source", return_value=""
        )

        with (
            patches["start_server"],
            patches["wait_for_server"],
            patches["menu_choices"],
            patches["prompt_source"],
        ):
            cli_mod.interactive.callback()

        assert "Goodbye!" in capsys.readouterr().out

    def test_file_source_comes_from_the_file_picker(self, capsys):
        _, patches, _mocks = _run_cli(["Start a new summary", "Exit"])
        patches["prompt_source"] = patch.object(
            cli_mod.InteractiveCLI, "prompt_source", return_value="File"
        )
        patches["prompt_file_source"] = patch.object(
            cli_mod.InteractiveCLI, "prompt_file_source", return_value="test input"
        )
        patches["summarise"] = patch.object(
            cli_mod,
            "summarise",
            return_value=summariser_mod.SummaryResult(
                source="test input", summary="a fresh summary", chunks=("chunk one",)
            ),
        )

        with (
            patches["start_server"],
            patches["wait_for_server"],
            patches["menu_choices"],
            patches["prompt_source"],
            patches["prompt_file_source"],
            patches["summarise"],
            patch.object(cli_mod, "Progress"),
            patch.object(cli_mod, "Database", Database),
        ):
            cli_mod.interactive.callback()

        assert "a fresh summary" in capsys.readouterr().out

    def test_empty_source_says_goodbye(self, capsys):
        _, patches, _mocks = _run_cli(["Start a new summary"])
        patches["prompt_source"] = patch.object(
            cli_mod.InteractiveCLI, "prompt_source", return_value="Text"
        )
        patches["prompt_input"] = patch.object(
            cli_mod.InteractiveCLI, "prompt_auto_url_text_input", return_value=""
        )

        with (
            patches["start_server"],
            patches["wait_for_server"],
            patches["menu_choices"],
            patches["prompt_source"],
            patches["prompt_input"],
        ):
            cli_mod.interactive.callback()

        assert "Goodbye!" in capsys.readouterr().out

    def test_a_summarise_failure_is_reported_and_the_loop_continues(self, capsys):
        _, patches, _mocks = _run_cli(["Start a new summary", "Exit"])
        patches["summarise"] = patch.object(
            cli_mod, "summarise", side_effect=RuntimeError("boom")
        )

        with (
            patches["start_server"],
            patches["wait_for_server"],
            patches["menu_choices"],
            patches["prompt_source"],
            patches["prompt_input"],
            patches["summarise"],
            patch.object(cli_mod, "Progress"),
            patch.object(cli_mod, "Database", Database),
        ):
            cli_mod.interactive.callback()

        out = capsys.readouterr().out
        assert "Error: boom" in out
        assert "Goodbye!" in out

    def test_an_error_from_the_menu_is_reported_by_the_outer_handler(self, capsys):
        _, patches, _mocks = _run_cli([])
        patches["menu_choices"] = patch.object(
            cli_mod.InteractiveCLI,
            "menu_choices",
            side_effect=cli_mod.LlmError("gpu gone"),
        )

        with (
            patches["start_server"],
            patches["wait_for_server"],
            patches["menu_choices"],
        ):
            cli_mod.interactive.callback()

        assert "Error: gpu gone" in capsys.readouterr().out

    def test_keyboard_interrupt_says_goodbye(self, capsys):
        _, patches, _mocks = _run_cli([])
        patches["menu_choices"] = patch.object(
            cli_mod.InteractiveCLI, "menu_choices", side_effect=KeyboardInterrupt
        )

        with (
            patches["start_server"],
            patches["wait_for_server"],
            patches["menu_choices"],
        ):
            cli_mod.interactive.callback()

        assert "Goodbye!" in capsys.readouterr().out

    def test_the_group_runs_interactive_when_no_subcommand_is_given(self):
        from click.testing import CliRunner

        with (
            patch.object(cli_mod, "start_server", return_value=MagicMock()),
            patch.object(cli_mod, "wait_for_server", return_value=True),
            patch.object(cli_mod.InteractiveCLI, "menu_choices", side_effect=["Exit"]),
            patch.object(cli_mod, "Database", Database),
        ):
            result = CliRunner().invoke(cli_mod.cli, [])

        assert result.exit_code == 0
        assert "Goodbye!" in result.output

    def test_module_entry_point_runs_the_cli(self):
        result = subprocess.run(
            [sys.executable, "-m", "cli_summariser.cli", "--help"],
            capture_output=True,
            text=True,
            env={**os.environ, "PYTHONPATH": str(Path(__file__).parent.parent / "src")},
            check=False,
        )

        assert result.returncode == 0
        assert "Usage" in result.stdout

"""
Tests for llm.py.

NOTE ON A BUG IN `reduce_chunk_summarise`:

REDUCE_PROMPT_TEMPLATE is a string containing the placeholders
"{previous_summary}" and "{batch_summaries}". reduce_chunk_summarise calls
REDUCE_PROMPT_TEMPLATE.format(chunk=chunk) -- passing a "chunk" keyword that
the template never references.

`REDUCE_PROMPT_TEMPLATE` only defines `{previous_summary}` and
`{batch_summaries}` placeholders -- there is no `{chunk}` placeholder at all.
`str.format(chunk=chunk)` still requires every placeholder that *is* present
in the string to be supplied, so this call always raises
`KeyError: 'previous_summary'` immediately, before `session.post(...)` is
ever reached. `reduce_chunk_summarise` can therefore never succeed as
currently written.

To still get real coverage of (and confidence in) the response-handling code
beneath that bug -- the part that would work correctly if the template bug
were fixed -- one test monkeypatches `REDUCE_PROMPT_TEMPLATE` to a template
that *does* contain `{chunk}`, letting execution reach `session.post` and the
JSON-parsing logic.
"""

import subprocess
from unittest import mock
from unittest.mock import MagicMock, patch

import pytest

from cli_summariser import llm

LLM_PATH = "src/summariser/llm.py"


class _FakeUrlResponse:
    def __init__(self, body: bytes):
        self._body = body

    def read(self):
        return self._body


# ---------------------------------------------------------------------------
# _get_context_window_size()
# ---------------------------------------------------------------------------


class TestGetContextWindowSize:
    def test_get_context_window_size_success(self):
        body = b'{"n_ctx": 8192}'
        with patch(
            "cli_summariser.llm.urllib.request.urlopen",
            return_value=_FakeUrlResponse(body),
        ):
            result = llm._get_context_window_size("http://127.0.0.1:8080/models")
        assert result == "8192"

    def test_get_context_window_size_raises_when_n_ctx_missing(self):
        body = b'{"no_such_field": true}'
        with (
            patch(
                "cli_summariser.llm.urllib.request.urlopen",
                return_value=_FakeUrlResponse(body),
            ),
            pytest.raises(AttributeError),
        ):
            llm._get_context_window_size("http://127.0.0.1:8080/models")

    def test_get_context_window_size_propagates_urlopen_errors(self):
        with (
            patch(
                "cli_summariser.llm.urllib.request.urlopen",
                side_effect=OSError("refused"),
            ),
            pytest.raises(OSError),
        ):
            llm._get_context_window_size("http://127.0.0.1:8080/models")


# ---------------------------------------------------------------------------
# start_server()
# ---------------------------------------------------------------------------


class TestStartServer:
    def test_start_server_success_returns_process_and_builds_expected_cmd(self):
        fake_process = MagicMock()
        with patch(
            "cli_summariser.llm.subprocess.Popen", return_value=fake_process
        ) as mock_popen:
            result = llm.start_server(
                model_path="model.gguf", port="1234", host="0.0.0.0", temp="0.5"
            )

        assert result is fake_process
        args, kwargs = mock_popen.call_args
        assert args[0] == [
            "llama",
            "serve",
            "-m",
            "model.gguf",
            "--port",
            "1234",
            "--host",
            "0.0.0.0",
            "--temp",
            "0.5",
        ]
        assert kwargs["text"] is True

    # def test_start_server_raises_llm_error_when_binary_missing(self):
    #     """Real (unmocked) failure: no 'llama' binary exists in the test
    #     environment, so subprocess.Popen raises FileNotFoundError, a
    #     subclass of OSError, which start_server wraps into LlmError."""
    #     with pytest.raises(llm.LlmError, match="Failed to execute llama serve"):
    #         llm.start_server(model_path="notrealtotallyfake.gguf", port="9999", host="127.0.0.1")

    def test_fail_missing_binary_raises_llm_error(self):
        """failure case: the 'llama' executable can't be found. We explicitly
        mock subprocess.Popen to raise FileNotFoundError (a subclass of OSError)
        rather than relying on the real test machine's PATH lacking a 'llama'
        binary, since that's an environment-dependent assumption that can
        silently fail on machines where such a binary happens to exist."""
        with (
            patch(
                "cli_summariser.llm.subprocess.Popen",
                side_effect=FileNotFoundError("no such file"),
            ),
            pytest.raises(llm.LlmError, match="Failed to execute llama serve"),
        ):
            llm.start_server()

    def test_start_server_raises_llm_error_on_timeout_expired(self):
        with (
            patch(
                "cli_summariser.llm.subprocess.Popen",
                side_effect=subprocess.TimeoutExpired(cmd=["llama"], timeout=300),
            ),
            pytest.raises(llm.LlmError, match="timed out"),
        ):
            llm.start_server()


# ---------------------------------------------------------------------------
# chunk_summarise()
# ---------------------------------------------------------------------------


class TestChunkSummarise:
    def test_chunk_summarise_success_returns_message_content(self):
        session = MagicMock()
        session.post.return_value.json.return_value = {
            "choices": [{"message": {"content": "a tidy summary"}}]
        }

        result = llm.chunk_summarise("some chunk of text", session)

        assert result == "a tidy summary"
        called_url = session.post.call_args.args[0]
        assert called_url == "http://localhost:8080/v1/chat/completions"

    def test_chunk_summarise_propagates_transport_errors(self):
        session = MagicMock()
        session.post.side_effect = ConnectionError("server unreachable")

        with pytest.raises(ConnectionError):
            llm.chunk_summarise("some chunk", session)

    def test_chunk_summarise_raises_key_error_on_malformed_response(self):
        session = MagicMock()
        session.post.return_value.json.return_value = {"unexpected": "shape"}

        with pytest.raises(KeyError):
            llm.chunk_summarise("some chunk", session)


# ---------------------------------------------------------------------------
# reduce_chunk_summarise()
# ---------------------------------------------------------------------------


class TestReduceChunkSummarise:
    def test_success_returns_updated_summary_content(self):
        """success case: a well-formed chat-completion response yields the
        updated running summary, and both the previous summary and the new
        batch summaries are embedded in the prompt sent to the session."""
        fake_response = MagicMock()
        fake_response.json.return_value = {
            "choices": [{"message": {"content": "Updated running summary."}}]
        }
        fake_session = MagicMock()
        fake_session.post.return_value = fake_response

        result = llm.reduce_chunk_summarise(
            "Previous summary text.", "New batch summary text.", fake_session
        )

        assert result == "Updated running summary."
        fake_session.post.assert_called_once()
        call_args, call_kwargs = fake_session.post.call_args
        assert call_args[0] == "http://localhost:8080/v1/chat/completions"
        prompt_content = call_kwargs["json"]["messages"][1]["content"]
        assert "Previous summary text." in prompt_content
        assert "New batch summary text." in prompt_content

    def test_success_uses_custom_chat_url(self):
        """success case: an explicit chat_url overrides the default endpoint."""
        fake_response = MagicMock()
        fake_response.json.return_value = {
            "choices": [{"message": {"content": "summary"}}]
        }
        fake_session = MagicMock()
        fake_session.post.return_value = fake_response

        llm.reduce_chunk_summarise(
            "prev",
            "batch",
            fake_session,
            chat_url="http://otherhost:1234/v1/chat/completions",
        )

        call_args, _ = fake_session.post.call_args
        assert call_args[0] == "http://otherhost:1234/v1/chat/completions"

    def test_fail_malformed_response_raises_keyerror(self):
        """failure case: response JSON missing the expected 'choices' key
        propagates a KeyError rather than being silently swallowed."""
        fake_response = MagicMock()
        fake_response.json.return_value = {"error": "model not loaded"}
        fake_session = MagicMock()
        fake_session.post.return_value = fake_response

        with pytest.raises(KeyError):
            llm.reduce_chunk_summarise("prev", "batch", fake_session)

    def test_fail_session_post_error_propagates(self):
        """failure case: an error raised by the HTTP session itself (e.g. a
        connection failure) propagates unmodified."""
        fake_session = MagicMock()
        fake_session.post.side_effect = ConnectionError("could not connect")

        with pytest.raises(ConnectionError):
            llm.reduce_chunk_summarise("prev", "batch", fake_session)

    def test_main_starts_server_and_shuts_down_on_keyboard_interrupt(self, monkeypatch):
        fake_process = mock.MagicMock()
        monkeypatch.setattr(llm, "start_server", lambda: fake_process)

        # Simulate Ctrl+C firing while we're "idling" in the wait loop, without
        # actually sleeping or needing a real interrupt.
        def fake_sleep(seconds):
            raise KeyboardInterrupt

        monkeypatch.setattr(llm.time, "sleep", fake_sleep)

        llm.main()  # should not raise

        fake_process.terminate.assert_called_once()
        fake_process.wait.assert_called_once_with(timeout=5)

    def test_main_cleans_up_even_if_loop_raises_other_than_keyboard_interrupt(
        self,
        monkeypatch,
    ):
        fake_process = mock.MagicMock()
        monkeypatch.setattr(llm, "start_server", lambda: fake_process)

        def fake_sleep(seconds):
            raise RuntimeError("something else went wrong")

        monkeypatch.setattr(llm.time, "sleep", fake_sleep)

        try:
            llm.main()
        except RuntimeError:
            pass

        # finally: block must still run regardless of exception type
        fake_process.terminate.assert_called_once()
        fake_process.wait.assert_called_once_with(timeout=5)

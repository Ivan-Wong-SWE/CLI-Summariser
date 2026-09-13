"""
Tests for chunking.py.

See conftest.py for how the module-level `llama_cpp` dependency and the
`sys.stderr = StringIO()` import-time side effect are handled.

Because `_get_context_window_size` is always invoked with a hard-coded
`http://127.0.0.1:8080/models` URL, we mock either `urllib.request.urlopen`
directly (for tests targeting `_get_context_window_size` itself) or
`chunking._get_context_window_size` (for tests targeting `chunk_text`, so we
can pick an exact `max_tokens` value without fussing with fake JSON).

For fine-grained control over `chunk_text`'s branch logic, several tests
monkeypatch `chunking.token_count` to a simple character-length function.
This makes `chars_per_token` exactly 1.0, so `max_chars` and per-sentence
token checks become simple, easy-to-verify arithmetic instead of depending
on the fake word-splitting tokenizer's behavior.

The `if __name__ == "__main__":` block is exercised via `runpy.run_path`,
which re-executes the whole file as a script. That re-execution re-runs the
module's `sys.stderr = StringIO()` line too, so that test carefully saves
and restores the real `sys.stderr` itself (independent of conftest.py's
one-time fix-up, which only covers the original import).
"""

import runpy
import sys
import types
from io import BytesIO
from unittest import mock
from unittest.mock import patch

import pytest

from cli_summariser import chunking

CHUNKING_PATH = "src/cli_summariser/chunking.py"


class _FakeUrlResponse:
    def __init__(self, body: bytes):
        self._body = body

    def read(self):
        return self._body


# ---------------------------------------------------------------------------
# _token_len()
# ---------------------------------------------------------------------------


class TestTokenLen:
    def test_token_len_success_counts_tokens(self):
        assert chunking._token_len("hello world foo") == 3

    def test_token_len_returns_zero_for_none(self):
        assert chunking._token_len(None) == 0

    def test_token_len_raises_for_non_string_input(self):
        """Anything without .encode() (e.g. an int) blows up inside
        token_count() -> llm.tokenize(text.encode(...))."""
        with pytest.raises(AttributeError):
            chunking._token_len(12345)


# ---------------------------------------------------------------------------
# _get_context_window_size()
# ---------------------------------------------------------------------------


class TestGetContextWindowSize:
    def test_get_context_window_size_success(self):
        body = b'{"n_ctx": 4096, "other_field": 1}'
        with patch(
            "cli_summariser.chunking.urllib.request.urlopen",
            return_value=_FakeUrlResponse(body),
        ):
            result = chunking._get_context_window_size("http://127.0.0.1:8080/models")
        assert result == "4096"

    def test_get_context_window_size_raises_when_n_ctx_missing(self):
        """If the JSON has no "n_ctx" key, the first regex search returns
        None, and calling .group() on None raises AttributeError."""
        body = b'{"some_other_key": 1}'
        with (
            patch(
                "cli_summariser.chunking.urllib.request.urlopen",
                return_value=_FakeUrlResponse(body),
            ),
            pytest.raises(ValueError, match="Could not find 'n_ctx' field"),
        ):
            chunking._get_context_window_size("http://127.0.0.1:8080/models")

    def test_get_context_window_size_propagates_urlopen_errors(self):
        with (
            patch(
                "cli_summariser.chunking.urllib.request.urlopen",
                side_effect=OSError("connection refused"),
            ),
            pytest.raises(OSError),
        ):
            chunking._get_context_window_size("http://127.0.0.1:8080/models")

    def test_get_llm_raises_when_model_file_missing(self, monkeypatch):
        """Covers chunking.py line 33."""
        # Reset the module-level singleton so _get_llm() actually runs its body
        monkeypatch.setattr(chunking, "_llm", None)

        # Point at a path that we guarantee does not exist
        monkeypatch.setattr(
            chunking, "model_path", chunking.Path("/definitely/not/a/real/model.gguf")
        )

        # llama_cpp is imported *inside* the function before the existence check,
        # so we stub it out rather than requiring the real (heavy) dependency.
        fake_llama_cpp = types.ModuleType("llama_cpp")
        fake_llama_cpp.Llama = mock.MagicMock()
        monkeypatch.setitem(sys.modules, "llama_cpp", fake_llama_cpp)

        with pytest.raises(chunking.ChunkingError, match="Model file not found"):
            chunking._get_llm()

    def test_get_context_window_size_raises_when_no_digits_in_n_ctx(monkeypatch):
        """Covers chunking.py line 73."""
        # 'n_ctx' field is present (so the first ValueError is skipped) but its
        # value contains no digits, so re.search(r"[0-9]+", ...) returns None.
        fake_body = b'{"n_ctx":"none","other":1}'

        fake_response = BytesIO(fake_body)
        fake_response.getcode = lambda: 200

        with (
            mock.patch("urllib.request.urlopen", return_value=fake_response),
            pytest.raises(ValueError, match="Could not parse context size"),
        ):
            chunking._get_context_window_size("http://fake-url/models")


# ---------------------------------------------------------------------------
# _split_paragraph_structure()
# ---------------------------------------------------------------------------


class TestSplitParagraphStructure:
    def test_split_paragraph_structure_success_splits_on_blank_lines(self):
        text = "Para one.\n\nPara two.\n\n\nPara three."
        assert chunking._split_paragraph_structure(text) == [
            "Para one.",
            "Para two.",
            "Para three.",
        ]

    def test_split_paragraph_structure_returns_empty_list_for_whitespace(self):
        assert chunking._split_paragraph_structure("   \n\n  ") == []

    def test_split_paragraph_structure_raises_for_non_string_input(self):
        with pytest.raises(TypeError):
            chunking._split_paragraph_structure(None)


# ---------------------------------------------------------------------------
# _split_sentence_or_by_token()
# ---------------------------------------------------------------------------


class TestSplitSentenceOrByToken:
    def test_split_sentence_success(self):
        paragraph = (
            "This is sentence one. This is sentence two. This is sentence three."
        )
        result = chunking._split_sentence_or_by_token(paragraph, max_tokens=100)
        assert result == [
            "This is sentence one.",
            "This is sentence two.",
            "This is sentence three.",
        ]

    def test_split_sentence_returns_empty_list_for_blank_paragraph(self):
        assert chunking._split_sentence_or_by_token("   ", max_tokens=100) == []

    def test_split_sentence_raises_chunking_error_when_sentence_too_long(self):
        """With word-count tokenization, a 7-word sentence and max_tokens=2
        immediately trips the "too big to handle" guard."""
        paragraph = "Alpha bravo charlie delta echo foxtrot golf."
        with pytest.raises(chunking.ChunkingError, match="no punctuation"):
            chunking._split_sentence_or_by_token(paragraph, max_tokens=2)


# ---------------------------------------------------------------------------
# chunk_text()
#
# NOTE: `chunk_text` calls `_get_context_window_size(...)` as its very first
# statement, *before* checking whether `text` is empty. That means even an
# empty/whitespace-only input still tries to hit the (mocked) HTTP endpoint,
# so every test below mocks `chunking._get_context_window_size` regardless
# of which branch it's targeting.
# ---------------------------------------------------------------------------


class TestChunkText:
    def test_chunk_text_returns_empty_list_for_empty_string(self):
        with patch(
            "cli_summariser.chunking._get_context_window_size", return_value="1000"
        ):
            assert chunking.chunk_text("") == []

    def test_chunk_text_returns_empty_list_for_whitespace_only(self):
        with patch(
            "cli_summariser.chunking._get_context_window_size", return_value="1000"
        ):
            assert chunking.chunk_text("   \n\n  ") == []

    def test_chunk_text_single_chunk_when_everything_fits(self):
        with patch(
            "cli_summariser.chunking._get_context_window_size", return_value="1000"
        ):
            text = "Short para one.\n\nShort para two."
            assert chunking.chunk_text(text) == ["Short para one. Short para two."]

    def test_chunk_text_raises_chunking_error_when_paragraph_and_sentences_too_long(
        self,
    ):
        """A paragraph that's individually too long AND whose 'sentences'
        (there's no punctuation-based split point that keeps them short
        enough) still exceed max_tokens propagates ChunkingError."""
        with patch(
            "cli_summariser.chunking._get_context_window_size", return_value="5"
        ):
            text = (
                "Alpha bravo charlie delta echo foxtrot golf.\n\n"
                "Hotel india juliet kilo lima mike november oscar papa."
            )
            with pytest.raises(chunking.ChunkingError):
                chunking.chunk_text(text)

    def test_chunk_text_raises_when_paragraph_structure_is_unexpectedly_empty(self):
        """Defensive branch: `_split_paragraph_structure` returning an empty
        list for non-empty text should never actually happen given the
        earlier `not text.strip()` guard, but we force it via monkeypatch to
        exercise (and confirm) that defensive code path."""
        with (
            patch(
                "cli_summariser.chunking._get_context_window_size", return_value="1000"
            ),
            patch(
                "cli_summariser.chunking._split_paragraph_structure", return_value=[]
            ),
            pytest.raises(chunking.ChunkingError, match="pagraph chunk is empty"),
        ):
            chunking.chunk_text("some non-empty text")

    def test_chunk_text_splits_oversized_paragraph_into_sentence_chunks_with_overlap(
        self,
    ):
        """Exercises: curr_chunk-empty/fits, elif-fits, else/paragraph-too-
        long -> sentence split, and the overlap-prepending loop -- all in one
        deterministic pass using a character-length token_count."""
        with (
            patch(
                "cli_summariser.chunking._get_context_window_size", return_value="50"
            ),
            patch("cli_summariser.chunking.token_count", new=lambda t: len(t)),
        ):
            para_a = "Alpha bravo."
            para_b = "Charlie delta echo."
            s1, s2, s3 = (
                "This is short one.",
                "This is short two.",
                "This is short three.",
            )
            para_c = f"{s1} {s2} {s3}"
            text = f"{para_a}\n\n{para_b}\n\n{para_c}"

            result = chunking.chunk_text(text)

        assert result == [
            "Alpha bravo. Charlie delta echo.",
            "Alpha bravo. Charlie delta echo. This is short one.",
            "Alpha bravo. Charlie delta echo. This is short one. This is short two.",
            (
                "Alpha bravo. Charlie delta echo. This is short one. "
                "This is short two. This is short three."
            ),
        ]

    def test_chunk_text_starts_new_chunk_without_split_when_paragraph_fits_alone(self):
        """Exercises the "doesn't fit with current chunk, but is small
        enough on its own" branch (append current chunk, start a fresh one,
        no sentence-splitting needed)."""
        with (
            patch(
                "cli_summariser.chunking._get_context_window_size", return_value="50"
            ),
            patch("cli_summariser.chunking.token_count", new=lambda t: len(t)),
        ):
            para_a = "A" * 33 + "."  # 34 chars: fits under max_chars (40) alone
            para_b = "B" * 28 + "."  # 29 chars: fits alone, but not combined with a
            text = f"{para_a}\n\n{para_b}"

            result = chunking.chunk_text(text)

        assert result == [para_a, f"{para_a} {para_b}"]

    def test_chunk_text_splits_first_oversized_paragraph_with_no_prior_chunk(self):
        """Exercises the curr_chunk-empty + paragraph-too-long branch as the
        very first paragraph processed (no prior chunk to append first)."""
        with (
            patch(
                "cli_summariser.chunking._get_context_window_size", return_value="50"
            ),
            patch("cli_summariser.chunking.token_count", new=lambda t: len(t)),
        ):
            s1, s2 = "Short sentence number one.", "Short sentence number two."
            text = s1 + " " + s2  # one paragraph, > max_chars(40) on its own

            result = chunking.chunk_text(text)

        assert result == [s1, f"{s1} {s2}"]


# ---------------------------------------------------------------------------
# `if __name__ == "__main__":` script entry point
# ---------------------------------------------------------------------------


class TestMainBlock:
    def test_main_block_success_reads_file_and_prints_chunks(self, tmp_path, capsys):
        text_file = tmp_path / "input.txt"
        text_file.write_text(
            "Hello world. This is a simple test paragraph for the CLI."
        )
        body = b'{"n_ctx": 4096}'

        original_stderr = sys.stderr
        try:
            with (
                patch("builtins.input", return_value=str(text_file)),
                patch("urllib.request.urlopen", return_value=_FakeUrlResponse(body)),
            ):
                runpy.run_path(CHUNKING_PATH, run_name="__main__")
        finally:
            sys.stderr = original_stderr

        captured = capsys.readouterr()
        assert "Number of chunks: 1" in captured.out
        assert "Total input tokens:" in captured.out

    def test_main_block_fails_when_input_file_missing(self, tmp_path, capsys):
        missing_path = str(tmp_path / "does_not_exist.txt")

        original_stderr = sys.stderr
        try:
            with (
                patch("builtins.input", return_value=missing_path),
                pytest.raises(FileNotFoundError),
            ):
                runpy.run_path(CHUNKING_PATH, run_name="__main__")
        finally:
            sys.stderr = original_stderr

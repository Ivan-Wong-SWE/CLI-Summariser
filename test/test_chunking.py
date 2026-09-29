import runpy
import sys
import types
from io import BytesIO
from unittest import mock
from unittest.mock import patch

import pytest

from cli_summariser import chunking

CHUNKING_PATH = "src/cli_summariser/chunking.py"
DEFAULT_URL = "http://127.0.0.1:8080/models"


class _FakeUrlResponse:
    def __init__(self, body: bytes):
        self._body = body

    def read(self):
        return self._body


def _char_token_count(text: str) -> int:
    # NB: parameter must be called `text` (chunk_text calls token_count(text=...))
    return len(text)


def _word_token_count(text: str) -> int:
    return len(text.split())


def _ctx(value):
    """Patch the context-window lookup (which returns a *string*)."""
    return patch(
        "cli_summariser.chunking._get_context_window_size",
        return_value=str(value),
    )


@pytest.fixture
def char_tokens(monkeypatch):
    monkeypatch.setattr(chunking, "token_count", _char_token_count)


@pytest.fixture
def word_tokens(monkeypatch):
    monkeypatch.setattr(chunking, "token_count", _word_token_count)


# ---------------------------------------------------------------------------
# token_count() / _token_len()
# ---------------------------------------------------------------------------


class TestTokenCount:
    def test_token_count_encodes_text_and_counts_tokens(self, monkeypatch):
        fake_llm = mock.MagicMock()
        fake_llm.tokenize.return_value = [1, 2, 3]
        monkeypatch.setattr(chunking, "_get_llm", lambda: fake_llm)

        assert chunking.token_count("abc") == 3
        fake_llm.tokenize.assert_called_once_with(b"abc", add_bos=False)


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
# _get_llm()
# ---------------------------------------------------------------------------


class TestGetLlm:
    def test_get_llm_raises_when_model_file_missing(self, monkeypatch):
        monkeypatch.setattr(chunking, "_llm", None)
        monkeypatch.setattr(
            chunking, "model_path", chunking.Path("/definitely/not/a/real/model.gguf")
        )

        fake_llama_cpp = types.ModuleType("llama_cpp")
        fake_llama_cpp.Llama = mock.MagicMock()
        monkeypatch.setitem(sys.modules, "llama_cpp", fake_llama_cpp)

        with pytest.raises(chunking.ChunkingError, match="Model file not found"):
            chunking._get_llm()

    def test_get_llm_loads_once_and_restores_stderr(self, monkeypatch, tmp_path):
        model_file = tmp_path / "fake.gguf"
        model_file.write_bytes(b"")
        monkeypatch.setattr(chunking, "_llm", None)
        monkeypatch.setattr(chunking, "model_path", model_file)

        fake_llama_cpp = types.ModuleType("llama_cpp")
        fake_llama_cpp.Llama = mock.MagicMock()
        monkeypatch.setitem(sys.modules, "llama_cpp", fake_llama_cpp)

        stderr_before = sys.stderr
        first = chunking._get_llm()
        second = chunking._get_llm()

        assert first is second  # cached after the first call
        fake_llama_cpp.Llama.assert_called_once_with(
            model_path=str(model_file), vocab_only=True, verbose=False
        )
        assert sys.stderr is stderr_before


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
            result = chunking._get_context_window_size(DEFAULT_URL)
        assert result == "4096"  # returned as a string, not an int

    def test_get_context_window_size_uses_default_url(self):
        with patch(
            "cli_summariser.chunking.urllib.request.urlopen",
            return_value=_FakeUrlResponse(b'{"n_ctx": 8}'),
        ) as urlopen:
            chunking._get_context_window_size()
        urlopen.assert_called_once_with(DEFAULT_URL)

    def test_get_context_window_size_raises_when_n_ctx_missing(self):
        body = b'{"some_other_key": 1}'
        with (
            patch(
                "cli_summariser.chunking.urllib.request.urlopen",
                return_value=_FakeUrlResponse(body),
            ),
            pytest.raises(ValueError, match="Could not find 'n_ctx' field"),
        ):
            chunking._get_context_window_size(DEFAULT_URL)

    def test_get_context_window_size_raises_when_no_digits_in_n_ctx(self):
        """'n_ctx' is present but its value has no digits, so the second
        regex returns None."""
        body = b'{"n_ctx":"none","other":1}'
        with (
            patch(
                "cli_summariser.chunking.urllib.request.urlopen",
                return_value=BytesIO(body),
            ),
            pytest.raises(ValueError, match="Could not parse context size"),
        ):
            chunking._get_context_window_size("http://fake-url/models")

    def test_get_context_window_size_propagates_urlopen_errors(self):
        with (
            patch(
                "cli_summariser.chunking.urllib.request.urlopen",
                side_effect=OSError("connection refused"),
            ),
            pytest.raises(OSError),
        ):
            chunking._get_context_window_size(DEFAULT_URL)


# ---------------------------------------------------------------------------
# _split_paragraph_structure()
# ---------------------------------------------------------------------------


class TestSplitParagraphStructure:
    def test_splits_on_blank_lines(self):
        text = "Para one.\n\nPara two.\n\n\nPara three."
        assert chunking._split_paragraph_structure(text) == [
            "Para one.",
            "Para two.",
            "Para three.",
        ]

    def test_whitespace_only_line_between_paragraphs_counts_as_blank(self):
        assert chunking._split_paragraph_structure("One.\n \nTwo.") == ["One.", "Two."]

    def test_strips_each_paragraph(self):
        assert chunking._split_paragraph_structure("  One  \n\n  Two  ") == [
            "One",
            "Two",
        ]

    def test_returns_empty_list_for_whitespace(self):
        assert chunking._split_paragraph_structure("   \n\n  ") == []

    def test_single_newlines_are_not_split(self):
        """Current behaviour: the single-newline fallback reassigns
        `paragraphs` but the function returns `ret`, so text without blank
        lines stays one paragraph (newline preserved)."""
        assert chunking._split_paragraph_structure("Line one.\nLine two.") == [
            "Line one.\nLine two."
        ]

    def test_raises_for_non_string_input(self):
        with pytest.raises(TypeError):
            chunking._split_paragraph_structure(None)


# ---------------------------------------------------------------------------
# _split_sentence_or_by_token()   (word-count tokens)
# ---------------------------------------------------------------------------


class TestSplitSentenceOrByToken:
    PARAGRAPH = "This is sentence one. This is sentence two. This is sentence three."

    def test_packs_sentences_greedily_when_they_fit(self, word_tokens):
        result = chunking._split_sentence_or_by_token(self.PARAGRAPH, max_tokens=100)
        assert result == [self.PARAGRAPH]

    def test_starts_new_chunk_when_limit_reached(self, word_tokens):
        # 4 + 4 = 8 <= 8 fits; adding the third (8 + 4 = 12) does not.
        result = chunking._split_sentence_or_by_token(self.PARAGRAPH, max_tokens=8)
        assert result == [
            "This is sentence one. This is sentence two.",
            "This is sentence three.",
        ]

    def test_returns_empty_list_for_blank_paragraph(self, word_tokens):
        assert chunking._split_sentence_or_by_token("   ", max_tokens=100) == []

    def test_raises_chunking_error_when_sentence_too_long(self, word_tokens):
        paragraph = "Alpha bravo charlie delta echo foxtrot golf."
        with pytest.raises(chunking.ChunkingError, match="no punctuation"):
            chunking._split_sentence_or_by_token(paragraph, max_tokens=2)

    def test_sentence_exactly_at_limit_is_rejected(self, word_tokens):
        """The guard is `>=`, so a 4-token sentence with max_tokens=4 raises,
        but max_tokens=5 is fine."""
        sentence = "This is sentence one."
        with pytest.raises(chunking.ChunkingError):
            chunking._split_sentence_or_by_token(sentence, max_tokens=4)
        assert chunking._split_sentence_or_by_token(sentence, max_tokens=5) == [
            sentence
        ]


# ---------------------------------------------------------------------------
# chunk_text()   (char-length tokens => chars_per_token == 1.0)
#
# ctx -> max_tokens:  "1000" -> 187,  "240" -> 45,  "50" -> 9,  "5" -> 0
# ---------------------------------------------------------------------------


class TestChunkText:
    def test_queries_the_default_server_url(self):
        with _ctx(1000) as ctx_mock:
            chunking.chunk_text("")
        ctx_mock.assert_called_once_with(DEFAULT_URL)

    def test_returns_empty_list_for_empty_string(self):
        with _ctx(1000):
            assert chunking.chunk_text("") == []

    def test_returns_empty_list_for_whitespace_only(self):
        with _ctx(1000):
            assert chunking.chunk_text("   \n\n  ") == []

    def test_single_chunk_when_everything_fits(self, char_tokens):
        with _ctx(1000):  # max_tokens = 187
            text = "Short para one.\n\nShort para two."
            assert chunking.chunk_text(text) == ["Short para one. Short para two."]

    def test_single_newline_text_is_one_chunk_with_newline_preserved(self, char_tokens):
        with _ctx(1000):
            assert chunking.chunk_text("Line one.\nLine two.") == [
                "Line one.\nLine two."
            ]

    def test_raises_when_sentence_exceeds_max_tokens(self, char_tokens):
        """ctx 50 -> max_tokens 9; a 44-char single sentence cannot be split."""
        with _ctx(50):
            text = "Alpha bravo charlie delta echo foxtrot golf."
            with pytest.raises(chunking.ChunkingError, match="no punctuation"):
                chunking.chunk_text(text)

    def test_raises_when_context_window_is_tiny(self, char_tokens):
        """ctx 5 -> int(5 * 0.75 / 4) == 0, so nothing can ever fit."""
        with _ctx(5), pytest.raises(chunking.ChunkingError):
            chunking.chunk_text("Hello world.")

    def test_raises_when_paragraph_structure_is_unexpectedly_empty(self, char_tokens):
        """Defensive branch: non-empty text but no paragraphs."""
        with (
            _ctx(1000),
            patch(
                "cli_summariser.chunking._split_paragraph_structure", return_value=[]
            ),
            pytest.raises(chunking.ChunkingError, match="pagraph chunk is empty"),
        ):
            chunking.chunk_text("some non-empty text")

    def test_splits_oversized_paragraph_into_sentence_chunks_with_overlap(
        self, char_tokens
    ):
        """ctx 240 -> max_tokens 45.

        para_a (12) fits; para_b: 19 + 12 = 31 <= 45 so it is merged ->
        "Alpha bravo. Charlie delta echo." (32 chars).
        para_c (58 chars) doesn't fit with it (58 + 32 > 45) and is itself
        too long, so it is sentence-split: s1+s2 = 37 <= 45 is packed, then
        s3 (37 + 20 = 57 > 45) starts a new chunk.

        Overlap uses the ORIGINAL previous chunk (all < 20 words, so the
        whole previous chunk is prepended).
        """
        with _ctx(240):
            para_a = "Alpha bravo."
            para_b = "Charlie delta echo."
            s1, s2, s3 = (
                "This is short one.",
                "This is short two.",
                "This is short three.",
            )
            text = f"{para_a}\n\n{para_b}\n\n{s1} {s2} {s3}"

            result = chunking.chunk_text(text)

        assert result == [
            "Alpha bravo. Charlie delta echo.",
            "Alpha bravo. Charlie delta echo. This is short one. This is short two.",
            "This is short one. This is short two. This is short three.",
        ]

    def test_starts_new_chunk_without_split_when_paragraph_fits_alone(
        self, char_tokens
    ):
        """34 + 29 = 63 > 45 so they can't share a chunk, but each fits alone."""
        with _ctx(240):
            para_a = "A" * 33 + "."  # 34 chars
            para_b = "B" * 28 + "."  # 29 chars
            result = chunking.chunk_text(f"{para_a}\n\n{para_b}")

        assert result == [para_a, f"{para_a} {para_b}"]

    def test_splits_first_oversized_paragraph_with_no_prior_chunk(self, char_tokens):
        """First paragraph is already > max_tokens (53 > 45): goes straight to
        sentence splitting (26 + 26 = 52 > 45, so one sentence per chunk)."""
        with _ctx(240):
            s1, s2 = "Short sentence number one.", "Short sentence number two."
            result = chunking.chunk_text(f"{s1} {s2}")

        assert result == [s1, f"{s1} {s2}"]

    def test_overlap_is_limited_to_last_20_words_of_previous_chunk(self, char_tokens):
        """Each paragraph is 119 chars (30 words); 119 + 119 > 187 so they are
        separate chunks. Overlap = last 20 words of the previous chunk."""
        words_a = [f"a{i:02d}" for i in range(30)]
        words_b = [f"b{i:02d}" for i in range(30)]
        para_a, para_b = " ".join(words_a), " ".join(words_b)

        with _ctx(1000):  # max_tokens = 187
            result = chunking.chunk_text(f"{para_a}\n\n{para_b}")

        assert result[0] == para_a
        assert result[1] == " ".join(words_a[-20:]) + " " + para_b

    def test_max_tokens_is_capped_at_2000(self, char_tokens):
        """ctx 100000 would give 18750 tokens, but it is capped at 2000, so
        1500 + 1000 chars must be split into two chunks."""
        para_a = "a" * 1500
        para_b = "b" * 1000

        with _ctx(100000):
            result = chunking.chunk_text(f"{para_a}\n\n{para_b}")

        assert result == [para_a, f"{para_a} {para_b}"]


# ---------------------------------------------------------------------------
# `if __name__ == "__main__":` script entry point
#
# runpy re-executes the module, so the fresh namespace has its own `_llm`
# (None) and re-reads CLI_SUMMARISER_MODEL_PATH. We point that at a real temp
# file so the model-exists check passes, and rely on conftest's llama_cpp stub.
# ---------------------------------------------------------------------------


class TestMainBlock:
    def test_main_block_success_reads_file_and_prints_chunks(
        self, tmp_path, capsys, monkeypatch
    ):
        model_file = tmp_path / "fake.gguf"
        model_file.write_bytes(b"")
        monkeypatch.setenv("CLI_SUMMARISER_MODEL_PATH", str(model_file))

        # runpy re-executes the module with a fresh `_llm`, so the real
        # llama_cpp would try to load the empty file above. Stub it with a
        # word-splitting tokenizer instead.
        fake_llm = mock.MagicMock()
        fake_llm.tokenize.side_effect = lambda data, add_bos=False: data.split()
        fake_llama_cpp = types.ModuleType("llama_cpp")
        fake_llama_cpp.Llama = mock.MagicMock(return_value=fake_llm)
        monkeypatch.setitem(sys.modules, "llama_cpp", fake_llama_cpp)

        content = "Hello world. This is a simple test paragraph for the CLI."
        text_file = tmp_path / "input.txt"
        text_file.write_text(content)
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

        out = capsys.readouterr().out
        assert "Chunk 1:" in out
        assert "Number of chunks: 1" in out
        assert "Total input tokens:" in out
        assert f"Len of input {len(content)}" in out

    def test_main_block_fails_when_input_file_missing(self, tmp_path):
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

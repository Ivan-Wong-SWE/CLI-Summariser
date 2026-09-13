"""
Tests for extract_text.py.

IMPORTANT NOTE ON A BUG IN THE SOURCE FILE:

    def extract_text(source: str | Path):
        if _is_url:
            return _extract_from_url
        ...

`_is_url` here is the *function object* itself, not a call to it
(`_is_url(source)`). A function object is always truthy in Python, so
`if _is_url:` is unconditionally True. As a result, `extract_text()`:

  * ALWAYS returns the `_extract_from_url` function object itself, uncalled
    -- it never actually fetches/reads anything.
  * NEVER reaches the file-path validation, the .pdf branch, or the
    plain-text-file branch, regardless of what `source` is.

This means those lines are dead code when reached through `extract_text()`
directly. To get real coverage of that (clearly intended, currently
unreachable) logic, several tests below monkeypatch the module-level name
`_is_url` to a falsy value before calling `extract_text()`. Because Python
looks up global names at call time (not at function-definition time), this
makes `if _is_url:` evaluate to False and lets execution fall through to the
"real" logic beneath it -- letting us verify that logic actually behaves as
intended, and giving the dead branches genuine coverage.

Because `extract_text()` never uses `source` before returning early, there is
no way to make a bare call to `extract_text()` itself raise -- it can't fail.
Its own "success"/"fail" tests therefore both assert the (buggy) return
behavior; the meaningful success/fail coverage of the underlying logic is
done via direct tests of `_is_url`, `_extract_from_url`, `_extract_from_pdf`,
and `_extract_from_text_file`.
"""

import urllib.error
from unittest.mock import MagicMock, patch

import pytest

from cli_summariser import extract_text as et

# ---------------------------------------------------------------------------
# extract_text()
# ---------------------------------------------------------------------------


class TestExtractText:
    # def test_extract_text_returns_extract_from_url_for_text_path(self):
    #     """Success (per the code's actual, buggy behavior): any string input
    #     short-circuits to returning the _extract_from_url function object."""
    #     result = et.extract_text("some_file.txt")
    #     assert result is et._extract_from_url

    # def test_extract_text_returns_extract_from_url_even_for_nonexistent_path(self):
    #     """'Fail' case for the intended behavior (an invalid path should
    #     arguably raise), but under the actual code this still just returns
    #     the function object uncalled -- it never even checks the path."""
    #     result = et.extract_text("/this/path/does/not/exist.pdf")
    #     assert result is et._extract_from_url

    def test_extract_text_reaches_invalid_path_branch_when_is_url_forced_falsy(self):
        with (
            patch.object(et, "_is_url", return_value=False),
            pytest.raises(et.TextExtractError, match="Invalid file path"),
        ):
            et.extract_text("/definitely/does/not/exist.txt")

    def test_extract_text_dispatches_to_pdf_branch_when_is_url_forced_falsy(
        self, tmp_path
    ):
        pdf_file = tmp_path / "doc.pdf"
        pdf_file.write_text("dummy")
        with (
            patch.object(et, "_is_url", return_value=False),
            patch.object(et, "_extract_from_pdf") as mock_pdf,
        ):
            et.extract_text(str(pdf_file))
            mock_pdf.assert_called_once()

    def test_extract_text_dispatches_to_text_branch_when_is_url_forced_falsy(
        self, tmp_path
    ):
        txt_file = tmp_path / "doc.txt"
        txt_file.write_text("dummy")
        with (
            patch.object(et, "_is_url", return_value=False),
            patch.object(et, "_extract_from_text_file") as mock_txt,
        ):
            et.extract_text(str(txt_file))
            mock_txt.assert_called_once()

    def test_extract_text_uses_url_extraction_for_url_source(self, monkeypatch):
        """Covers extract_text.py's URL branch (the missing coverage line)."""
        monkeypatch.setattr(et, "_is_url", lambda s: True)
        monkeypatch.setattr(
            et, "_extract_from_url", lambda s: "text pulled from the page"
        )

        result = et.extract_text("https://example.com/article")

        assert result == "text pulled from the page"


# ---------------------------------------------------------------------------
# _is_url()
# ---------------------------------------------------------------------------


class TestIsUrl:
    def test_is_url_true_for_https(self):
        assert et._is_url("https://example.com/page") is True

    def test_is_url_true_for_http(self):
        assert et._is_url("http://example.com/page") is True

    def test_is_url_false_for_non_http_scheme(self):
        assert et._is_url("ftp://example.com/file") is False

    def test_is_url_false_for_plain_path(self):
        assert et._is_url("/home/user/file.txt") is False

    def test_is_url_false_when_urlparse_raises(self):
        """Passing something urlparse can't handle (e.g. an int) makes
        urlparse raise AttributeError internally; the bare except in
        _is_url should catch it and return False."""
        assert et._is_url(12345) is False


# ---------------------------------------------------------------------------
# _extract_from_url()
# ---------------------------------------------------------------------------


class TestExtractFromUrl:
    def test_extract_from_url_success_returns_raw_response_object(self):
        """Note: because of `if not text and not text.strip()` short-
        circuiting (the response object is truthy, so `not text` is False
        and `.strip()` is never called), the function returns the raw
        urlopen() response object as-is -- it does not decode/extract text."""
        fake_response = MagicMock()
        with patch(
            "cli_summariser.extract_text.urllib.request.urlopen",
            return_value=fake_response,
        ):
            result = et._extract_from_url("http://example.com")
        assert result is fake_response

    def test_extract_from_url_raises_on_empty_string_response(self):
        """If urlopen() ever returns something falsy but string-like (''),
        the not-text-and-not-strip check does trigger, raising."""
        with (
            patch(
                "cli_summariser.extract_text.urllib.request.urlopen", return_value=""
            ),
            pytest.raises(et.TextExtractError, match="No content extracted from url"),
        ):
            et._extract_from_url("http://example.com")

    def test_extract_from_url_raises_text_extract_error_on_http_error(self):
        http_err = urllib.error.HTTPError(
            "http://example.com", 404, "Not Found", hdrs=None, fp=None
        )
        with (
            patch(
                "cli_summariser.extract_text.urllib.request.urlopen",
                side_effect=http_err,
            ),
            pytest.raises(et.TextExtractError, match="Failed to fetch"),
        ):
            et._extract_from_url("http://example.com")

    def test_extract_from_url_raises_text_extract_error_on_generic_exception(self):
        with (
            patch(
                "cli_summariser.extract_text.urllib.request.urlopen",
                side_effect=ValueError("boom"),
            ),
            pytest.raises(et.TextExtractError, match="Error retrieving"),
        ):
            et._extract_from_url("http://example.com")


# ---------------------------------------------------------------------------
# _extract_from_pdf()
# ---------------------------------------------------------------------------


class _FakePage:
    def __init__(self, text):
        self._text = text

    def extract_text(self):
        return self._text


class _FakeReader:
    def __init__(self, pages):
        self.pages = pages


class TestExtractFromPdf:
    def test_extract_from_pdf_success_concatenates_page_text(self):
        """Note the source appends a literal 'n' (not a newline) between
        pages -- `page.extract_text() + "n"` -- so we assert that exact,
        buggy-but-real output."""
        pages = [_FakePage("Hello world"), _FakePage("Second page")]
        with patch(
            "cli_summariser.extract_text.PdfReader", return_value=_FakeReader(pages)
        ):
            result = et._extract_from_pdf("fake.pdf")
        assert result == "Hello worldnSecond pagen"

    def test_extract_from_pdf_raises_when_pdf_has_no_pages(self):
        with (
            patch(
                "cli_summariser.extract_text.PdfReader", return_value=_FakeReader([])
            ),
            pytest.raises(et.TextExtractError, match="No content extracted from pdf"),
        ):
            et._extract_from_pdf("empty.pdf")

    def test_extract_from_pdf_raises_when_reader_construction_fails(self):
        with (
            patch(
                "cli_summariser.extract_text.PdfReader",
                side_effect=Exception("corrupt file"),
            ),
            pytest.raises(et.TextExtractError, match="Error extracting text from"),
        ):
            et._extract_from_pdf("corrupt.pdf")

    def test_extract_from_pdf_raises_when_page_text_is_none(self):
        """A page returning None from extract_text() causes `text += None`
        to raise a TypeError inside the try block, which gets wrapped."""
        with (
            patch(
                "cli_summariser.extract_text.PdfReader",
                return_value=_FakeReader([_FakePage(None)]),
            ),
            pytest.raises(et.TextExtractError, match="Error extracting text from"),
        ):
            et._extract_from_pdf("nonetext.pdf")


# ---------------------------------------------------------------------------
# _extract_from_text_file()
# ---------------------------------------------------------------------------


class TestExtractFromTextFile:
    def test_extract_from_text_file_success_reads_full_content(self, tmp_path):
        file_path = tmp_path / "sample.txt"
        file_path.write_text("line one\nline two\n")
        result = et._extract_from_text_file(str(file_path))
        assert result == "line one\nline two\n"

    def test_extract_from_text_file_raises_when_file_missing(self, tmp_path):
        missing = tmp_path / "does_not_exist.txt"
        with pytest.raises(et.TextExtractError, match="Error extracting text from"):
            et._extract_from_text_file(str(missing))

    def test_extract_from_text_file_raises_when_file_is_empty(self, tmp_path):
        empty_file = tmp_path / "empty.txt"
        empty_file.write_text("")
        with pytest.raises(
            et.TextExtractError, match="No content extracted from text file"
        ):
            et._extract_from_text_file(str(empty_file))

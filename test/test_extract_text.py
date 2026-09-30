from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import requests

from cli_summariser import extract_text as et

REQUESTS_GET = "cli_summariser.extract_text.requests.get"
PDF_READER = "cli_summariser.extract_text.PdfReader"


def _fake_response(html: str) -> MagicMock:
    response = MagicMock()
    response.content = html.encode("utf-8")
    response.raise_for_status.return_value = None
    return response


# ---------------------------------------------------------------------------
# extract_text()
# ---------------------------------------------------------------------------


class TestExtractText:
    def test_url_source_is_dispatched_to_extract_from_url(self):
        with patch.object(
            et, "_extract_from_url", return_value="text from the page"
        ) as mock_url:
            result = et.extract_text("https://example.com/article")

        assert result == "text from the page"
        mock_url.assert_called_once_with("https://example.com/article")

    def test_url_source_never_touches_the_filesystem_helpers(self):
        with (
            patch.object(et, "_extract_from_url", return_value="x"),
            patch.object(et, "_extract_from_pdf") as mock_pdf,
            patch.object(et, "_extract_from_text_file") as mock_txt,
        ):
            et.extract_text("http://example.com/file.pdf")

        mock_pdf.assert_not_called()
        mock_txt.assert_not_called()

    def test_raises_for_nonexistent_path(self):
        with pytest.raises(et.TextExtractError, match="Invalid file path"):
            et.extract_text("/definitely/does/not/exist.txt")

    def test_raises_for_directory(self, tmp_path):
        with pytest.raises(et.TextExtractError, match="Invalid file path"):
            et.extract_text(str(tmp_path))

    def test_non_http_scheme_is_treated_as_a_path(self):
        with pytest.raises(et.TextExtractError, match="Invalid file path"):
            et.extract_text("ftp://example.com/file.txt")

    def test_pdf_file_is_dispatched_to_pdf_extractor(self, tmp_path):
        pdf_file = tmp_path / "doc.pdf"
        pdf_file.write_text("dummy")
        with patch.object(et, "_extract_from_pdf", return_value="pdf text") as mock_pdf:
            result = et.extract_text(str(pdf_file))

        assert result == "pdf text"
        mock_pdf.assert_called_once_with(pdf_file)

    def test_pdf_suffix_check_is_case_insensitive(self, tmp_path):
        pdf_file = tmp_path / "DOC.PDF"
        pdf_file.write_text("dummy")
        with (
            patch.object(et, "_extract_from_pdf", return_value="pdf") as mock_pdf,
            patch.object(et, "_extract_from_text_file") as mock_txt,
        ):
            et.extract_text(str(pdf_file))

        mock_pdf.assert_called_once()
        mock_txt.assert_not_called()

    @pytest.mark.parametrize("name", ["doc.txt", "notes.md", "no_extension"])
    def test_other_files_are_dispatched_to_text_extractor(self, tmp_path, name):
        file_path = tmp_path / name
        file_path.write_text("dummy")
        with (
            patch.object(et, "_extract_from_text_file", return_value="txt") as mock_txt,
            patch.object(et, "_extract_from_pdf") as mock_pdf,
        ):
            result = et.extract_text(str(file_path))

        assert result == "txt"
        mock_txt.assert_called_once_with(file_path)
        mock_pdf.assert_not_called()

    def test_accepts_path_objects(self, tmp_path):
        file_path = tmp_path / "doc.txt"
        file_path.write_text("hello from a Path object")

        assert et.extract_text(file_path) == "hello from a Path object"

    def test_end_to_end_text_file(self, tmp_path):
        file_path = tmp_path / "sample.txt"
        file_path.write_text("line one\nline two\n")

        assert et.extract_text(str(file_path)) == "line one\nline two\n"


# ---------------------------------------------------------------------------
# _is_url()
# ---------------------------------------------------------------------------


class TestIsUrl:
    def test_true_for_https(self):
        assert et._is_url("https://example.com/page") is True

    def test_true_for_http(self):
        assert et._is_url("http://example.com/page") is True

    def test_false_for_non_http_scheme(self):
        assert et._is_url("ftp://example.com/file") is False

    def test_false_for_plain_path(self):
        assert et._is_url("/home/user/file.txt") is False

    def test_false_for_windows_path(self):
        assert et._is_url(r"C:\Users\me\file.txt") is False

    def test_false_when_urlparse_raises_attribute_error(self):
        """urlparse(int) raises AttributeError internally; it is caught."""
        assert et._is_url(12345) is False

    def test_false_when_urlparse_raises_value_error(self):
        """A malformed IPv6 host makes urlparse raise ValueError."""
        assert et._is_url("http://[invalid") is False


# ---------------------------------------------------------------------------
# _extract_from_url()
# ---------------------------------------------------------------------------


class TestExtractFromUrl:
    def test_success_returns_visible_text_separated_by_newlines(self):
        html = "<html><body><p>Hello</p><p>World</p></body></html>"
        with patch(REQUESTS_GET, return_value=_fake_response(html)):
            assert et._extract_from_url("http://example.com") == "Hello\nWorld"

    def test_strips_script_style_nav_and_footer(self):
        html = (
            "<html><head><style>body {color: red}</style></head><body>"
            "<nav>Menu</nav><script>alert(1)</script>"
            "<p>Keep me</p><footer>Copyright</footer>"
            "</body></html>"
        )
        with patch(REQUESTS_GET, return_value=_fake_response(html)):
            result = et._extract_from_url("http://example.com")

        assert result == "Keep me"

    def test_sends_user_agent_and_timeout(self):
        response = _fake_response("<p>hi</p>")
        with patch(REQUESTS_GET, return_value=response) as mock_get:
            et._extract_from_url("http://example.com")

        args, kwargs = mock_get.call_args
        assert args == ("http://example.com",)
        assert "Mozilla" in kwargs["headers"]["User-Agent"]
        assert kwargs["timeout"] == 10
        response.raise_for_status.assert_called_once()

    def test_raises_when_page_has_no_visible_text(self):
        html = "<html><body><script>var x = 1;</script><nav>Menu</nav></body></html>"
        with (
            patch(REQUESTS_GET, return_value=_fake_response(html)),
            pytest.raises(
                et.TextExtractError, match="No content was extracted from the URL"
            ),
        ):
            et._extract_from_url("http://example.com")

    def test_wraps_http_errors(self):
        response = _fake_response("<p>nope</p>")
        response.raise_for_status.side_effect = requests.HTTPError("404 Not Found")
        with (
            patch(REQUESTS_GET, return_value=response),
            pytest.raises(et.TextExtractError, match="Failed to fetch http://x.com"),
        ):
            et._extract_from_url("http://x.com")

    def test_wraps_connection_errors(self):
        with (
            patch(REQUESTS_GET, side_effect=requests.ConnectionError("refused")),
            pytest.raises(et.TextExtractError, match="Failed to fetch") as exc_info,
        ):
            et._extract_from_url("http://example.com")

        assert isinstance(exc_info.value.__cause__, requests.ConnectionError)

    def test_wraps_timeouts(self):
        with (
            patch(REQUESTS_GET, side_effect=requests.Timeout("too slow")),
            pytest.raises(et.TextExtractError, match="Failed to fetch"),
        ):
            et._extract_from_url("http://example.com")

    def test_non_requests_exceptions_propagate_unwrapped(self):
        """Only requests.RequestException is translated to TextExtractError."""
        with (
            patch(REQUESTS_GET, side_effect=ValueError("boom")),
            pytest.raises(ValueError, match="boom"),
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
    def test_success_concatenates_page_text(self):
        """The source appends a literal 'n' (not a newline) after each page,
        so that exact output is asserted here."""
        pages = [_FakePage("Hello world"), _FakePage("Second page")]
        with patch(PDF_READER, return_value=_FakeReader(pages)):
            result = et._extract_from_pdf(Path("fake.pdf"))

        assert result == "Hello worldnSecond pagen"

    def test_passes_the_path_to_pdfreader(self):
        pdf_path = Path("some/doc.pdf")
        with patch(PDF_READER, return_value=_FakeReader([_FakePage("x")])) as reader:
            et._extract_from_pdf(pdf_path)

        reader.assert_called_once_with(pdf_path)

    def test_raises_when_pdf_has_no_pages(self):
        with (
            patch(PDF_READER, return_value=_FakeReader([])),
            pytest.raises(et.TextExtractError, match="No content extracted from pdf"),
        ):
            et._extract_from_pdf(Path("empty.pdf"))

    def test_pages_with_empty_text_still_return_the_separators(self):
        """Because of the 'n' separator, a PDF whose pages have empty text
        yields "n" per page and does NOT trip the empty check."""
        with patch(PDF_READER, return_value=_FakeReader([_FakePage("")])):
            assert et._extract_from_pdf(Path("blank.pdf")) == "n"

    def test_raises_when_reader_construction_fails(self):
        with (
            patch(PDF_READER, side_effect=Exception("corrupt file")),
            pytest.raises(et.TextExtractError, match="Error extracting text from"),
        ):
            et._extract_from_pdf(Path("corrupt.pdf"))

    def test_raises_when_page_text_is_none(self):
        """`None + "n"` raises TypeError inside the try block, which is wrapped."""
        with (
            patch(PDF_READER, return_value=_FakeReader([_FakePage(None)])),
            pytest.raises(et.TextExtractError, match="Error extracting text from"),
        ):
            et._extract_from_pdf(Path("nonetext.pdf"))


# ---------------------------------------------------------------------------
# _extract_from_text_file()
# ---------------------------------------------------------------------------


class TestExtractFromTextFile:
    def test_success_reads_full_content(self, tmp_path):
        file_path = tmp_path / "sample.txt"
        file_path.write_text("line one\nline two\n")

        assert et._extract_from_text_file(file_path) == "line one\nline two\n"

    def test_raises_when_file_missing(self, tmp_path):
        missing = tmp_path / "does_not_exist.txt"
        with pytest.raises(et.TextExtractError, match="Error extracting text from"):
            et._extract_from_text_file(missing)

    def test_raises_when_file_is_empty(self, tmp_path):
        empty_file = tmp_path / "empty.txt"
        empty_file.write_text("")
        with pytest.raises(
            et.TextExtractError, match="No content extracted from text file"
        ):
            et._extract_from_text_file(empty_file)

    def test_whitespace_only_file_is_returned_as_is(self, tmp_path):
        """Current behaviour: `not text and not text.strip()` is False for
        whitespace-only content, so no error is raised."""
        blank_file = tmp_path / "blank.txt"
        blank_file.write_text("  \n\n ")

        assert et._extract_from_text_file(blank_file) == "  \n\n "

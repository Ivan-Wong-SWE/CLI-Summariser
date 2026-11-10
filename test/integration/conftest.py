"""Shared fixtures and test doubles for the integration layer.

The integration layer mocks only the outermost boundary: the HTTP transport to
the model server and, for chunking, the tokenizer. Real extraction, chunking,
storage and retrieval all run.
"""

import pytest

from cli_summariser.llm import QA_SYSTEM_ROLE_PROMPT


class FakeResponse:
    """The one response shape every cli_summariser LLM call expects."""

    def __init__(self, content):
        self._content = content

    def json(self):
        return {"choices": [{"message": {"content": self._content}}]}


class FakeSession:
    """Stands in for requests.Session at the HTTP boundary only."""

    def __init__(self):
        self.posts = []

    def post(self, url, json=None, **kwargs):
        self.posts.append(json)
        system = json["messages"][0]["content"]
        user = json["messages"][1]["content"]
        if system == QA_SYSTEM_ROLE_PROMPT:
            content = "ATP is made in the mitochondria"
        elif user.startswith("Merge the following summaries"):
            content = "merged summary"
        else:
            content = "a chunk summary"
        return FakeResponse(content)

    def qa_posts(self):
        return [
            post
            for post in self.posts
            if post["messages"][0]["content"] == QA_SYSTEM_ROLE_PROMPT
        ]

    def combine_posts(self):
        return [
            post
            for post in self.posts
            if post["messages"][1]["content"].startswith(
                "Merge the following summaries"
            )
        ]


@pytest.fixture
def fake_session():
    return FakeSession()


@pytest.fixture
def word_tokens(monkeypatch):
    """Deterministic word-count tokens and a context window large enough that
    the whole document is chunked without touching the model server."""
    monkeypatch.setattr(
        "cli_summariser.chunking.token_count", lambda text: len(text.split())
    )
    monkeypatch.setattr(
        "cli_summariser.summariser.token_count", lambda text: len(text.split())
    )
    monkeypatch.setattr(
        "cli_summariser.chunking._get_context_window_size", lambda url: "1000000"
    )

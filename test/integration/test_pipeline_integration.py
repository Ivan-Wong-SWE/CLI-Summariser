"""Integration test: real extraction, chunking, reduce tree, storage, retrieval
and query cache, with only the model-server HTTP boundary faked."""

from cli_summariser.query import ask
from cli_summariser.store import Database
from cli_summariser.summariser import summarise

DOCUMENT = (
    "The mitochondria produce ATP through oxidative phosphorylation.\n\n"
    "Ribosomes build proteins from amino acids.\n\n"
    "ATP powers muscle contraction during exercise."
)


def test_summarise_persist_and_answer_through_the_real_pipeline(
    fake_session, word_tokens, tmp_path
):
    document = tmp_path / "document.txt"
    document.write_text(DOCUMENT, encoding="utf-8")
    db = Database()

    result = summarise(input=str(document), session=fake_session)

    assert result.source == DOCUMENT
    assert result.summary
    assert result.chunks

    summary_id = db.save_summary(
        source_text=result.source,
        source_type="file",
        source_ref=str(document),
        summary=result.summary,
        model="tiny",
        chunks=result.chunks,
    )
    stored_chunks = db.get_chunks(summary_id)
    assert [c["chunk_order"] for c in stored_chunks] == list(range(len(result.chunks)))
    assert [c["chunk_text"] for c in stored_chunks] == list(result.chunks)

    question = "where is ATP made?"
    first = ask(summary_id=summary_id, question=question, db=db, session=fake_session)
    second = ask(summary_id=summary_id, question=question, db=db, session=fake_session)

    assert first == second == "ATP is made in the mitochondria"
    # The repeat was served from SQLite, not from the model.
    assert len(fake_session.qa_posts()) == 1


def test_a_multi_chunk_document_runs_the_real_reduce_tree(
    fake_session, word_tokens, tmp_path, monkeypatch
):
    """A document too large for one chunk exercises the real combine path:
    chunk_summarise per chunk, then reduce_many_summaries over the results."""
    monkeypatch.setattr(
        "cli_summariser.chunking._get_context_window_size", lambda url: "1000"
    )
    document = tmp_path / "long.txt"
    document.write_text(
        "\n\n".join(
            f"Paragraph {i} covers topic {i} with several words that must be "
            "tokenised. " * 2
            for i in range(12)
        ),
        encoding="utf-8",
    )
    db = Database()

    result = summarise(input=str(document), session=fake_session)

    assert len(result.chunks) > 1
    assert result.summary == "merged summary"
    assert len(fake_session.combine_posts()) == 1

    summary_id = db.save_summary(
        source_text=result.source,
        source_type="file",
        source_ref=str(document),
        summary=result.summary,
        model="tiny",
        chunks=result.chunks,
    )
    assert len(db.get_chunks(summary_id)) == len(result.chunks)

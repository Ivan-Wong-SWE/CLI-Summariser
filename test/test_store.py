import sqlite3

import pytest

from cli_summariser import store
from cli_summariser.store import PROJECT_ROOT, Database, DatabaseError, db_path


def test_db_path_is_inside_repo_by_default(monkeypatch):
    """The default is the repo root, so clear the override to test it. The
    autouse fixture in conftest sets one for every other test."""
    monkeypatch.delenv("CLI_SUMMARISER_DB_PATH", raising=False)

    path = db_path()
    assert path.name == "summaries.db"
    assert path.parent == PROJECT_ROOT


def test_db_path_honours_env_override(tmp_path, monkeypatch):
    target = tmp_path / "custom.db"
    monkeypatch.setenv("CLI_SUMMARISER_DB_PATH", str(target))
    assert db_path() == target


def test_schema_is_created_on_first_open(tmp_path, monkeypatch):
    monkeypatch.setenv("CLI_SUMMARISER_DB_PATH", str(tmp_path / "s.db"))
    db = Database()
    with db.connect() as conn:
        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
    names = {row[0] for row in rows}
    assert {"summaries", "source_chunks", "query_cache"} <= names


def test_keeping_only_the_last_ten_summaries(tmp_path, monkeypatch):
    monkeypatch.setenv("CLI_SUMMARISER_DB_PATH", str(tmp_path / "s.db"))
    db = Database()
    for i in range(13):
        db.save_summary(
            source_text=f"text {i}",
            source_type="text",
            source_ref=f"ref {i}",
            summary=f"summary {i}",
            model="tiny",
            chunks=[f"chunk {i}"],
        )

    recent = db.recent_summaries()
    assert len(recent) == 10
    assert recent[0]["summary"] == "summary 12"

    # The evicted rows must not leave orphaned chunks behind (FK cascade).
    ids = [row["id"] for row in recent]
    placeholders = ",".join("?" * len(ids))
    with db.connect() as conn:
        orphaned = conn.execute(
            f"SELECT COUNT(*) FROM source_chunks WHERE summary_id NOT IN ({placeholders})",
            ids,
        ).fetchone()[0]
    assert orphaned == 0


def test_resummarising_same_source_updates_in_place(tmp_path, monkeypatch):
    monkeypatch.setenv("CLI_SUMMARISER_DB_PATH", str(tmp_path / "s.db"))
    db = Database()
    first = db.save_summary(
        source_text="same text",
        source_type="text",
        source_ref="r",
        summary="old",
        model="tiny",
        chunks=["a"],
    )
    second = db.save_summary(
        source_text="same text",
        source_type="text",
        source_ref="r",
        summary="new",
        model="tiny",
        chunks=["a", "b"],
    )

    assert first == second
    row = db.get_summary(first)
    assert row["summary"] == "new"
    assert [c["chunk_order"] for c in db.get_chunks(first)] == [0, 1]


def test_cache_round_trip(tmp_path, monkeypatch):
    monkeypatch.setenv("CLI_SUMMARISER_DB_PATH", str(tmp_path / "s.db"))
    db = Database()
    summary_id = db.save_summary(
        source_text="src",
        source_type="text",
        source_ref="r",
        summary="sum",
        model="tiny",
        chunks=["body"],
    )

    assert db.cached_answer("key") is None
    db.cache_answer("key", summary_id, "question", "answer")
    assert db.cached_answer("key") == "answer"


def test_resummarising_a_stored_summary_survives_eviction(tmp_path, monkeypatch):
    """An upsert must not evict the row it just wrote.

    Eviction orders by autoincrement id while the upsert refreshes created_at,
    so the two could disagree about which row is "newest". Ordering by id is
    the safe choice: a DO UPDATE never changes the rowid, and every row present
    is already within the newest `keep`, so the updated row cannot fall outside
    the eviction window. This test pins that invariant.
    """
    monkeypatch.setenv("CLI_SUMMARISER_DB_PATH", str(tmp_path / "s.db"))
    db = Database()
    for i in range(10):
        db.save_summary(
            source_text=f"s{i}",
            source_type="text",
            source_ref=f"r{i}",
            summary=f"sum{i}",
            model="tiny",
            chunks=["c"],
        )

    # Re-save the oldest stored source at capacity: the UPSERT path.
    summary_id = db.save_summary(
        source_text="s0",
        source_type="text",
        source_ref="r0",
        summary="sum0-again",
        model="tiny",
        chunks=["c", "d"],
    )

    row = db.get_summary(summary_id)
    assert row is not None, "the just-written row was evicted by its own write"
    assert row["summary"] == "sum0-again"
    assert [c["chunk_order"] for c in db.get_chunks(summary_id)] == [0, 1]


def test_token_count_length_mismatch_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setenv("CLI_SUMMARISER_DB_PATH", str(tmp_path / "s.db"))
    db = Database()
    with pytest.raises(ValueError, match="token_counts has 1 entries for 2 chunks"):
        db.save_summary(
            source_text="src",
            source_type="text",
            source_ref="r",
            summary="sum",
            model="tiny",
            chunks=["a", "b"],
            token_counts=[1],
        )


@pytest.mark.parametrize("keep", [0, -1])
def test_keep_below_one_is_rejected(keep):
    """`keep=0` would evict the row just written, leaving a dangling id, and
    `keep=-1` makes LIMIT -1 mean "no eviction". Both are caller errors."""
    with pytest.raises(ValueError, match="keep must be at least 1"):
        Database().save_summary(
            source_text="src",
            source_type="text",
            source_ref="r",
            summary="sum",
            model="tiny",
            chunks=["c"],
            keep=keep,
        )


class TestDatabaseConnectErrorBranches:
    def test_a_mkdir_failure_is_wrapped_in_a_database_error(self, tmp_path):
        blocker = tmp_path / "blocker"
        blocker.write_text("not a directory")
        db = Database(path=blocker / "db.sqlite")

        with pytest.raises(DatabaseError, match="Cannot create database directory"):
            db.recent_summaries()

    def test_a_broken_schema_is_wrapped_in_a_database_error(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setattr(store, "SCHEMA", "THIS IS NOT VALID SQL;")
        db = Database(path=tmp_path / "s.db")

        with pytest.raises(DatabaseError, match="Failed to initialise"):
            db.recent_summaries()

    def test_a_sqlite_failure_is_wrapped_in_a_database_error(
        self, tmp_path, monkeypatch
    ):
        def boom(*args, **kwargs):
            raise sqlite3.Error("disk I/O error")

        monkeypatch.setattr(store.sqlite3, "connect", boom)
        db = Database(path=tmp_path / "s.db")

        with pytest.raises(DatabaseError, match="SQLite error in"):
            db.recent_summaries()

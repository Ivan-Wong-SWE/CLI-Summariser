"""SQLite-backed store for the last few summaries and their source text.

Stdlib only: sqlite3 ships with Python, so adding a database needs no new
dependency. Every method opens its own short-lived connection because the CLI
is the only writer and SQLite is process-local; that keeps this module usable
from tests and from the interactive loop without shared connection state.
"""

from __future__ import annotations

import hashlib
import os
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Bump when the schema changes; currently only used for the meta table.
SCHEMA_VERSION = 1

# Keep the last N summaries; older rows are evicted on every write.
MAX_SUMMARIES = 10

SCHEMA = """
CREATE TABLE IF NOT EXISTS summaries (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    source_key   TEXT NOT NULL UNIQUE,
    source_type  TEXT NOT NULL,
    source_ref   TEXT NOT NULL,
    summary      TEXT NOT NULL,
    model        TEXT NOT NULL,
    created_at   TEXT NOT NULL,
    chunk_count  INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS source_chunks (
    summary_id   INTEGER NOT NULL REFERENCES summaries(id) ON DELETE CASCADE,
    chunk_order  INTEGER NOT NULL,
    chunk_text   TEXT NOT NULL,
    token_count  INTEGER NOT NULL,
    byte_length  INTEGER NOT NULL,
    PRIMARY KEY (summary_id, chunk_order)
);

CREATE TABLE IF NOT EXISTS query_cache (
    cache_key    TEXT PRIMARY KEY,
    summary_id   INTEGER NOT NULL REFERENCES summaries(id) ON DELETE CASCADE,
    question     TEXT NOT NULL,
    answer       TEXT NOT NULL,
    created_at   TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_source_chunks_lookup
    ON source_chunks (summary_id, chunk_order);

CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


class DatabaseError(RuntimeError):
    """Raised when the local SQLite store cannot be read or written."""


def db_path() -> Path:
    """Location of the summaries database.

    Defaults to the repo root so the store is versioned with the project;
    tests and CI override it with CLI_SUMMARISER_DB_PATH to avoid touching
    the working tree.
    """
    override = os.environ.get("CLI_SUMMARISER_DB_PATH")
    if override:
        return Path(override)
    return PROJECT_ROOT / "summaries.db"


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def source_key_for(text: str) -> str:
    """Content hash of the extracted source text.

    Used as the unique key so re-summarising the same PDF or URL updates the
    existing row instead of appending a duplicate.
    """
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class Database:
    """Thin wrapper over the summaries database."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or db_path()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn: sqlite3.Connection | None = None
        try:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                raise DatabaseError(
                    f"Cannot create database directory {self.path.parent}: {exc}"
                ) from exc
            conn = sqlite3.connect(str(self.path))
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON")
            # WAL cannot be switched on inside a transaction, and executescript
            # opens one implicitly, so it has to run before the schema script.
            conn.execute("PRAGMA journal_mode = WAL")
            try:
                conn.executescript(SCHEMA)
            except sqlite3.Error as exc:
                raise DatabaseError(f"Failed to initialise {self.path}: {exc}") from exc
            yield conn
            conn.commit()
        except sqlite3.Error as exc:
            raise DatabaseError(f"SQLite error in {self.path}: {exc}") from exc
        finally:
            if conn is not None:
                conn.close()

    # -- writes ---------------------------------------------------------

    def save_summary(
        self,
        *,
        source_text: str,
        source_type: str,
        source_ref: str,
        summary: str,
        model: str,
        chunks: Sequence[str],
        token_counts: Sequence[int] | None = None,
        keep: int = MAX_SUMMARIES,
    ) -> int:
        """Store a summary plus its chunks, then evict to `keep` rows.

        Returns the summary id. Re-saving the same source text updates the
        existing row (and its chunks) in place.
        """
        if keep < 1:
            raise ValueError(f"keep must be at least 1, got {keep}")
        key = source_key_for(source_text)
        # A rough token count when the caller does not have the real one; the
        # chunk sizes are what retrieval's byte budget reasons about, so this
        # only needs to be the right order of magnitude.
        if token_counts is None:
            counts = [len(c) // 4 for c in chunks]
        else:
            counts = list(token_counts)
            if len(counts) != len(chunks):
                raise ValueError(
                    f"token_counts has {len(counts)} entries for {len(chunks)} chunks"
                )

        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO summaries
                    (source_key, source_type, source_ref, summary, model,
                     created_at, chunk_count)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(source_key) DO UPDATE SET
                    source_type = excluded.source_type,
                    source_ref  = excluded.source_ref,
                    summary     = excluded.summary,
                    model       = excluded.model,
                    created_at  = excluded.created_at,
                    chunk_count = excluded.chunk_count
                """,
                (
                    key,
                    source_type,
                    source_ref,
                    summary,
                    model,
                    utc_now(),
                    len(chunks),
                ),
            )
            summary_id = int(
                conn.execute(
                    "SELECT id FROM summaries WHERE source_key = ?", (key,)
                ).fetchone()[0]
            )
            conn.execute(
                "DELETE FROM source_chunks WHERE summary_id = ?", (summary_id,)
            )
            conn.executemany(
                """
                INSERT INTO source_chunks
                    (summary_id, chunk_order, chunk_text, token_count, byte_length)
                VALUES (?, ?, ?, ?, ?)
                """,
                [
                    (summary_id, i, chunk, counts[i], len(chunk.encode("utf-8")))
                    for i, chunk in enumerate(chunks)
                ],
            )
            self._evict(conn, keep=keep)
            return summary_id

    def _evict(self, conn: sqlite3.Connection, keep: int) -> None:
        """Drop all but the newest `keep` summaries; chunks cascade away."""
        conn.execute(
            """
            DELETE FROM summaries
            WHERE id NOT IN (SELECT id FROM summaries ORDER BY id DESC LIMIT ?)
            """,
            (keep,),
        )

    # -- reads ----------------------------------------------------------

    def recent_summaries(self, limit: int = MAX_SUMMARIES) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT id, source_ref, source_type, summary, created_at
                FROM summaries ORDER BY id DESC LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_summary(self, summary_id: int) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM summaries WHERE id = ?", (summary_id,)
            ).fetchone()
        return dict(row) if row else None

    def get_chunks(self, summary_id: int) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT chunk_order, chunk_text, token_count, byte_length
                FROM source_chunks WHERE summary_id = ? ORDER BY chunk_order
                """,
                (summary_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    # -- question/answer cache -----------------------------------------

    def cached_answer(self, cache_key: str) -> str | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT answer FROM query_cache WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
        return row["answer"] if row else None

    def cache_answer(
        self, cache_key: str, summary_id: int, question: str, answer: str
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO query_cache
                    (cache_key, summary_id, question, answer, created_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    answer    = excluded.answer,
                    created_at = excluded.created_at
                """,
                (cache_key, summary_id, question, answer, utc_now()),
            )

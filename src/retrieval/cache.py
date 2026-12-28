"""Remember the results of past searches on disk."""

import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path

from pydantic import TypeAdapter

from src.models import MinimalSource

CACHE_FILE = "queries.sqlite"
_SOURCES = TypeAdapter(list[MinimalSource])


class QueryCache:
    """Results of past searches, valid for one version of the index.

    SQLite comes with Python and lets the CLI and the API share the file.
    The cache is only a shortcut: if it fails, the search runs normally.
    """

    def __init__(self, processed_directory: Path) -> None:
        """Choose the file. It is created by the first put."""
        self.path = processed_directory / CACHE_FILE

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """Open the database, then save and close it."""
        with closing(sqlite3.connect(self.path, timeout=1)) as database:
            with database:
                database.execute(
                    "CREATE TABLE IF NOT EXISTS results (version TEXT, "
                    "query TEXT, k INTEGER, mode TEXT, sources TEXT, "
                    "PRIMARY KEY (version, query, k, mode))"
                )
                yield database

    def get(
        self, version: str, query: str, k: int, mode: str
    ) -> list[MinimalSource] | None:
        """Return the saved result, or None if there is none."""
        try:
            with self._connect() as database:
                row = database.execute(
                    "SELECT sources FROM results WHERE version = ? "
                    "AND query = ? AND k = ? AND mode = ?",
                    (version, query, k, mode),
                ).fetchone()
            return _SOURCES.validate_json(row[0]) if row else None
        except (sqlite3.Error, ValueError):
            return None

    def put(
        self,
        version: str,
        query: str,
        k: int,
        mode: str,
        sources: list[MinimalSource],
    ) -> None:
        """Save a result, and forget those of older indexes."""
        try:
            with self._connect() as database:
                database.execute(
                    "DELETE FROM results WHERE version != ?", (version,)
                )
                database.execute(
                    "INSERT OR REPLACE INTO results VALUES (?, ?, ?, ?, ?)",
                    (version, query, k, mode,
                     _SOURCES.dump_json(sources).decode()),
                )
        except (sqlite3.Error, ValueError):
            pass

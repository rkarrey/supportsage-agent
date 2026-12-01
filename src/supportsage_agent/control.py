"""Cross-process control flags (the supervisor pause switch), stored in a small SQLite table."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path


class ControlFlags:
    """Flags shared between the agent and the supervisor panel through one SQLite file.

    A connection is opened per call and closed before returning, so no file handle stays open.
    """

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.execute("CREATE TABLE IF NOT EXISTS control_flags (name TEXT PRIMARY KEY, value INTEGER NOT NULL)")
        return conn

    def is_paused(self) -> bool:
        if not self.db_path.exists():
            return False
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT value FROM control_flags WHERE name = 'paused'").fetchone()
        return bool(row[0]) if row else False

    def set_paused(self, value: bool) -> None:
        with closing(self._connect()) as conn, conn:
            conn.execute(
                "INSERT INTO control_flags (name, value) VALUES ('paused', ?) "
                "ON CONFLICT(name) DO UPDATE SET value = excluded.value",
                (int(bool(value)),),
            )

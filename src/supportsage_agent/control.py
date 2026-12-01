"""Cross-process control flags (the supervisor pause switch), stored in a small SQLite table.

R19: the flag has its own database file (`Settings.control_db`), separate from the checkpointer's `state_db`, so a
flag read never waits on a checkpoint write. Earlier versions kept the flag in `state_db`; a paused flag there is
honored and copied to the new file the first time the new file has no flag row (`legacy_path`).
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

_TABLE = "CREATE TABLE IF NOT EXISTS control_flags (name TEXT PRIMARY KEY, value INTEGER NOT NULL)"
_READ = "SELECT value FROM control_flags WHERE name = 'paused'"


class ControlFlags:
    """Flags shared between the agent and the supervisor panel through one SQLite file.

    A connection is opened per call and closed before returning, so no file handle stays open. Read errors raise;
    callers fail closed (an unreadable flag counts as paused).
    """

    def __init__(self, db_path: Path, legacy_path: Path | None = None):
        self.db_path = Path(db_path)
        self.legacy_path = Path(legacy_path) if legacy_path is not None else None
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.execute(_TABLE)
        return conn

    def _legacy_paused(self) -> bool:
        """The old location's flag (the checkpointer's file); a file or table that does not exist reads False."""
        if self.legacy_path is None or not self.legacy_path.exists():
            return False
        with closing(sqlite3.connect(self.legacy_path, timeout=10)) as conn:
            try:
                row = conn.execute(_READ).fetchone()
            except sqlite3.OperationalError as exc:
                if "no such table" in str(exc):
                    return False
                raise
        return bool(row[0]) if row else False

    def is_paused(self) -> bool:
        if not self.db_path.exists() and (self.legacy_path is None or not self.legacy_path.exists()):
            return False
        with closing(self._connect()) as conn:
            row = conn.execute(_READ).fetchone()
        if row is not None:
            return bool(row[0])
        paused = self._legacy_paused()  # once: the new file gets a row now, so the old one is not read again
        self.set_paused(paused)
        return paused

    def set_paused(self, value: bool) -> None:
        with closing(self._connect()) as conn, conn:
            conn.execute(
                "INSERT INTO control_flags (name, value) VALUES ('paused', ?) "
                "ON CONFLICT(name) DO UPDATE SET value = excluded.value",
                (int(bool(value)),),
            )


def control_flags(settings) -> ControlFlags:
    """The pause flag every process uses: `settings.control_db`, migrating a flag left in `settings.state_db`."""
    return ControlFlags(settings.control_db, legacy_path=settings.state_db)

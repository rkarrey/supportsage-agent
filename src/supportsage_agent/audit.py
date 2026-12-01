"""Append-only JSONL audit log: one JSON line per event."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path


NL = b"\n"


class AuditLog:
    def __init__(self, path: Path):
        self.path = Path(path)

    def append(self, event_type: str, ticket_id: str, **data) -> None:
        event = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "type": event_type,
            "ticket_id": ticket_id,
            **data,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._drop_truncated_tail()
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")

    def _drop_truncated_tail(self) -> None:
        """If a previous append was cut off (the file does not end with a newline), cut the file back to its last
        complete line, so the next event is not glued onto the broken one."""
        if not self.path.exists() or self.path.stat().st_size == 0:
            return
        with self.path.open("rb+") as f:
            data = f.read()
            if data.endswith(NL):
                return
            f.truncate(data.rfind(NL) + 1)

    def read(self) -> list[dict]:
        if not self.path.exists():
            return []
        with self.path.open(encoding="utf-8") as f:
            lines = [(n, line) for n, line in enumerate(f, 1) if line.strip()]
        events = []
        for i, (n, line) in enumerate(lines):
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError as exc:
                if i == len(lines) - 1:
                    break  # truncated final line from an interrupted append
                raise ValueError(f"corrupt audit log {self.path}: malformed JSON on line {n}") from exc
        return events

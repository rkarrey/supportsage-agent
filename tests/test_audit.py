import json
from datetime import datetime

import pytest

from supportsage_agent.audit import AuditLog


def test_audit_roundtrip_preserves_order(tmp_path):
    log = AuditLog(tmp_path / "audit.jsonl")
    log.append("ticket_started", "T1")
    log.append("tool_call", "T1", name="get_account", ok=True, attempts=1)
    log.append("ticket_finished", "T1", disposition="resolved")
    events = log.read()
    assert [e["type"] for e in events] == ["ticket_started", "tool_call", "ticket_finished"]
    assert events[1]["name"] == "get_account" and events[1]["attempts"] == 1
    assert all(e["ticket_id"] == "T1" for e in events)
    assert datetime.fromisoformat(events[0]["ts"]).utcoffset().total_seconds() == 0


def test_audit_appends_one_json_line_per_event(tmp_path):
    path = tmp_path / "audit.jsonl"
    log = AuditLog(path)
    log.append("a", "T1")
    log.append("b", "T2", note="x")
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert [json.loads(line)["type"] for line in lines] == ["a", "b"]


def test_audit_creates_missing_parent_dir(tmp_path):
    path = tmp_path / "x" / "y" / "audit.jsonl"
    AuditLog(path).append("a", "T1")
    assert path.exists()


def test_audit_read_missing_or_blank(tmp_path):
    path = tmp_path / "audit.jsonl"
    log = AuditLog(path)
    assert log.read() == []
    path.write_text("", encoding="utf-8")
    assert log.read() == []
    log.append("a", "T1")
    with path.open("a", encoding="utf-8") as f:
        f.write("\n")
    log.append("b", "T1")
    assert [e["type"] for e in log.read()] == ["a", "b"]


def test_audit_read_skips_truncated_final_line(tmp_path):
    path = tmp_path / "audit.jsonl"
    log = AuditLog(path)
    log.append("a", "T1")
    log.append("b", "T1")
    with path.open("a", encoding="utf-8") as f:
        f.write('{"ts": "2026-11-30T00:00:00+00:00", "type": "c", "tick')
    assert [e["type"] for e in log.read()] == ["a", "b"]


def test_audit_read_raises_on_corrupt_middle_line(tmp_path):
    path = tmp_path / "audit.jsonl"
    log = AuditLog(path)
    log.append("a", "T1")
    with path.open("a", encoding="utf-8") as f:
        f.write('{"broken\n')
    log.append("c", "T1")
    with pytest.raises(ValueError, match="line 2"):
        log.read()


def test_audit_append_after_truncated_line_does_not_glue_events(tmp_path):
    path = tmp_path / "audit.jsonl"
    log = AuditLog(path)
    log.append("first", "T1")
    with path.open("a", encoding="utf-8") as f:
        f.write('{"type": "half", "ticket_i')  # an interrupted append: no closing, no newline
    log.append("second", "T1")
    events = log.read()
    assert [e["type"] for e in events] == ["first", "second"]


def test_audit_append_after_only_a_truncated_line_starts_clean(tmp_path):
    path = tmp_path / "audit.jsonl"
    path.write_text('{"type": "half"', encoding="utf-8")
    log = AuditLog(path)
    log.append("only", "T1")
    assert [e["type"] for e in log.read()] == ["only"]

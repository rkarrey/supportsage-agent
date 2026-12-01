"""The supervisor page (Task 14, ruling R17) with AppTest: it reads only a tmp audit log and the pause flag."""

from streamlit.testing.v1 import AppTest

from supportsage_agent.audit import AuditLog
from supportsage_agent.control import ControlFlags
from tests import app_support
from tests.app_support import SUPERVISOR, TIMEOUT, texts

settings = app_support.settings  # fixture


def test_supervisor_page_with_an_empty_log_renders(settings):
    at = AppTest.from_file(SUPERVISOR, default_timeout=TIMEOUT).run()
    assert not at.exception
    assert any("No finished tickets yet" in t for t in texts(at.info))
    assert not at.warning
    assert "Running" in [m.value for m in at.metric]


def _seed(settings):
    audit = AuditLog(settings.audit_path)
    for i, disposition in enumerate(["escalated", "escalated", "escalated", "resolved"]):
        tid = f"TCK-{i}"
        audit.append("ticket_started", tid, customer_id="CUST-1001")
        audit.append("tool_call", tid, name="search_kb", ok=True, attempts=1, error=None)
        if disposition == "escalated":
            audit.append("escalation", tid, reason="weak evidence", low_confidence=False, packet={})
        audit.append("ticket_finished", tid, disposition=disposition, agent_seconds=2.0 + i, total_seconds=30.0 + i,
                     tokens_in=1000, tokens_out=100, cost_usd=0.001)


def test_supervisor_page_shows_warning_banner_and_metrics(settings):
    _seed(settings)
    at = AppTest.from_file(SUPERVISOR, default_timeout=TIMEOUT).run()
    assert not at.exception
    assert "escalation rate 75% is above the 50% threshold" in texts(at.warning)
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Resolved"] == "1" and metrics["Escalated"] == "3"
    assert metrics["Escalation rate"] == "75%"
    assert any("under the 120 s target" in t for t in texts(at.success))
    assert at.expander[0].label.replace("\\", "").startswith("TCK-3")  # newest first (label is escaped)


def test_pause_toggle_writes_the_flag(settings):
    at = AppTest.from_file(SUPERVISOR, default_timeout=TIMEOUT).run()
    at.toggle(key="pause_toggle").set_value(True).run()
    assert not at.exception
    assert ControlFlags(settings.state_db).is_paused() is True
    assert "Paused" in [m.value for m in at.metric]
    at.toggle(key="pause_toggle").set_value(False).run()
    assert ControlFlags(settings.state_db).is_paused() is False


def test_corrupt_audit_log_shows_an_error_and_still_renders(settings):
    settings.audit_path.parent.mkdir(parents=True, exist_ok=True)
    settings.audit_path.write_text('{"type": "ticket_started"\nnot json\n{"type": "x", "ticket_id": "T"}\n', encoding="utf-8")
    at = AppTest.from_file(SUPERVISOR, default_timeout=TIMEOUT).run()
    assert not at.exception
    assert any("corrupt audit log" in t for t in texts(at.error))
    assert any("No finished tickets yet" in t for t in texts(at.info))

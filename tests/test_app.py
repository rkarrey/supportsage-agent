"""The Streamlit pages (Task 14, ruling R17), driven with streamlit.testing.v1.AppTest.

The supervisor page reads a tmp audit log and flag; the chat page gets a fake service through `ui_helpers.get_service`
(no graph, no model).
"""

import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from supportsage_agent.agent import AgentResult, Decision
from supportsage_agent.audit import AuditLog
from supportsage_agent.control import ControlFlags
from supportsage_agent.handoff import HandoffPacket
from tests.fakes import make_settings

APP = Path(__file__).resolve().parents[1] / "app"
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))
import ui_helpers  # noqa: E402

CHAT = str(APP / "agent_app.py")
SUPERVISOR = str(APP / "pages" / "2_Supervisor.py")
TIMEOUT = 30


@pytest.fixture
def settings(tmp_path, monkeypatch):
    s = make_settings(tmp_path)
    monkeypatch.setattr(ui_helpers, "get_settings", lambda: s)
    return s


def texts(elements) -> list[str]:
    return [e.value for e in elements]


def button(at, label):
    return next(b for b in at.button if b.label == label)


# ---- supervisor page ----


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
    assert [e.label for e in at.expander][0].startswith("TCK-3")  # newest first


def test_pause_toggle_writes_the_flag(settings):
    at = AppTest.from_file(SUPERVISOR, default_timeout=TIMEOUT).run()
    at.toggle(key="pause_toggle").set_value(True).run()
    assert not at.exception
    assert ControlFlags(settings.state_db).is_paused() is True
    assert "Paused" in [m.value for m in at.metric]
    at.toggle(key="pause_toggle").set_value(False).run()
    assert ControlFlags(settings.state_db).is_paused() is False


# ---- chat page with a fake service ----

CARD = {
    "tool": "send_reply", "args": {"text": "We refunded the duplicate charge."}, "draft": "We refunded the duplicate charge.",
    "sources": [{"source_id": "billing-faq", "rerank_score": 2.5}], "risk_reason": "Sends a message to the customer.",
    "tier": 2, "approval_id": "card-1",
}
PACKET = HandoffPacket(
    ticket_id="TCK-FAKE0002", ticket_summary="Question about SSO", customer={"customer_id": "CUST-1002"},
    recommendation="LOW CONFIDENCE: maybe enable SSO", evidence=[{"source_id": "sso", "rerank_score": -4.2}],
    tool_trace=[{"name": "search_kb", "ok": True}], reason="weak evidence: best rerank score -4.20 below -3.0",
    unresolved=["No further detail recorded."], low_confidence=True,
)


class FakeService:
    def __init__(self, first: str = "card", paused: bool = False, decide_error: str | None = None):
        self.first, self.paused, self.decide_error = first, paused, decide_error
        self.results: dict[str, AgentResult] = {}
        self.decisions: list = []
        self.outcomes: list = []
        self.started: list = []

    def start_ticket(self, customer_id, text, ticket_id=None):
        self.started.append((customer_id, text))
        if self.first == "card":
            result = AgentResult(status="awaiting_approval", pending=dict(CARD), ticket_id="TCK-FAKE0001")
        else:
            result = AgentResult(status="escalated", packet=PACKET, ticket_id=PACKET.ticket_id)
        self.results[result.ticket_id] = result
        return result

    def get_ticket(self, ticket_id):
        return self.results.get(ticket_id)

    def decide(self, ticket_id, decision: Decision):
        self.decisions.append((ticket_id, decision))
        if self.decide_error:
            raise ValueError(self.decide_error)
        self.results[ticket_id] = AgentResult(status="resolved", ticket_id=ticket_id)
        return self.results[ticket_id]

    def record_outcome(self, ticket_id, value, note=""):
        self.outcomes.append((ticket_id, value, note))
        packet = self.results[ticket_id].packet.model_copy(update={"outcome": {"value": value, "note": note}})
        self.results[ticket_id] = self.results[ticket_id].model_copy(update={"packet": packet})
        return packet

    def list_pending(self):
        return [{"ticket_id": t, "customer_id": "CUST-1001", "tool": r.pending["tool"], "tier": r.pending["tier"]}
                for t, r in self.results.items() if r.status == "awaiting_approval"]

    def run_info(self, ticket_id):
        return {"writes": [{"tool": "send_reply", "args": {"text": "We refunded the duplicate charge."}}],
                "finish": {"disposition": "resolved", "agent_seconds": 4.2, "total_seconds": 31.0, "cost_usd": 0.0012}}

    def is_paused(self):
        return self.paused


@pytest.fixture
def fake(settings, monkeypatch):
    def install(**kw):
        svc = FakeService(**kw)
        monkeypatch.setattr(ui_helpers, "get_service", lambda: svc)
        return svc

    return install


def submit(text="I was charged twice."):
    at = AppTest.from_file(CHAT, default_timeout=TIMEOUT).run()
    assert not at.exception
    at.text_area(key="ticket_text").input(text)
    button(at, "Run ticket").click().run()
    assert not at.exception
    return at


def test_form_submit_shows_the_approval_card(fake):
    svc = fake()
    at = submit()
    assert svc.started == [("CUST-1001", "I was charged twice.")]
    assert at.text_area(key="edit_text_card-1").value == CARD["args"]["text"]
    assert {"Approve", "Save edit and approve", "Reject"} <= {b.label for b in at.button}
    page = " ".join(texts(at.markdown) + texts(at.caption))
    assert "billing-faq" in page and "2.50" in page and "Sends a message to the customer." in page


def test_approve_shows_the_resolved_message(fake):
    svc = fake()
    at = submit()
    button(at, "Approve").click().run()
    assert not at.exception
    assert svc.decisions == [("TCK-FAKE0001", Decision(approval_id="card-1", action="approve"))]
    assert any("Resolved" in t for t in texts(at.success))


def test_edit_then_approve_sends_the_edited_arguments(fake):
    svc = fake()
    at = submit()
    at.text_area(key="edit_text_card-1").input("An edited reply.")
    button(at, "Save edit and approve").click().run()
    assert svc.decisions[0][1] == Decision(approval_id="card-1", action="edit", edited_args={"text": "An edited reply."})


def test_decide_error_is_shown_inline(fake):
    svc = fake(decide_error="invalid approval decision: the supervisor pause is on")
    at = submit()
    button(at, "Approve").click().run()
    assert not at.exception
    assert any("supervisor pause is on" in t for t in texts(at.error))
    assert svc.results["TCK-FAKE0001"].status == "awaiting_approval"


def test_escalated_result_shows_the_handoff_card_and_records_an_outcome(fake):
    svc = fake(first="escalated")
    at = submit("Do you support SSO?")
    page = " ".join(texts(at.markdown) + texts(at.caption) + texts(at.warning))
    for part in ("Question about SSO", "CUST-1002", "maybe enable SSO", "sso", "weak evidence", "No further detail"):
        assert part in page
    assert "Low confidence" in page
    selector = at.selectbox(key="outcome_TCK-FAKE0002")
    assert len(selector.options) == 4
    selector.select_index(1)
    at.text_input(key="outcome_note_TCK-FAKE0002").input("right call")
    button(at, "Record outcome").click().run()
    assert not at.exception
    assert svc.outcomes == [("TCK-FAKE0002", "guess_right", "right call")]
    assert button(at, "Record outcome").disabled


def test_pause_indicator_shows_when_the_flag_is_set(fake):
    fake(paused=True)
    at = AppTest.from_file(CHAT, default_timeout=TIMEOUT).run()
    assert not at.exception
    assert "Supervisor pause is ON: new tickets will be escalated" in texts(at.sidebar.warning)

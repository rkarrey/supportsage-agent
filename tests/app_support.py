"""Shared setup for the Streamlit page tests: the app folder on sys.path, a tmp Settings patched into the pages, and
a fake AgentService (no graph, no model) whose methods mirror the real service's signatures."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from supportsage_agent.agent import AgentResult, Decision
from supportsage_agent.handoff import HandoffPacket
from tests.fakes import make_settings

APP = Path(__file__).resolve().parents[1] / "app"
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))
import ui_helpers  # noqa: E402

CHAT = str(APP / "agent_app.py")
SUPERVISOR = str(APP / "pages" / "2_Supervisor.py")
TIMEOUT = 30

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
    """Mirrors every AgentService method the pages call (a parity test checks the signatures)."""

    def __init__(self, first: str = "card", card: dict | None = None, decide_error: str | None = None,
                 list_error: Exception | None = None):
        self.first, self.card, self.decide_error, self.list_error = first, dict(card or CARD), decide_error, list_error
        self.results: dict[str, AgentResult] = {}
        self.decisions: list = []
        self.outcomes: list = []
        self.started: list = []
        self.reconciled = 0
        self.ids = iter(f"TCK-FAKE{n:04d}" for n in range(1, 100))

    def new_ticket_id(self):
        return next(self.ids)

    def start_ticket(self, customer_id, text, ticket_id=None):
        self.started.append((customer_id, text, ticket_id))
        if self.first == "card":
            result = AgentResult(status="awaiting_approval", pending=dict(self.card), ticket_id=ticket_id)
        else:
            result = AgentResult(status="escalated", packet=PACKET.model_copy(update={"ticket_id": ticket_id}),
                                 ticket_id=ticket_id)
        self.results[ticket_id] = result
        return result

    def get_ticket(self, ticket_id):
        return self.results.get(ticket_id)

    def decide(self, ticket_id, decision: Decision):
        self.decisions.append((ticket_id, decision))
        if self.decide_error:
            raise ValueError(self.decide_error)
        current = self.results[ticket_id]
        if current.status != "awaiting_approval" or decision.approval_id != current.pending["approval_id"]:
            raise ValueError("invalid approval decision: the decision is for a different or already-decided approval")
        self.results[ticket_id] = AgentResult(status="resolved", ticket_id=ticket_id)
        return self.results[ticket_id]

    def record_outcome(self, ticket_id, value, note=""):
        self.outcomes.append((ticket_id, value, note))
        packet = self.results[ticket_id].packet.model_copy(update={"outcome": {"value": value, "note": note}})
        self.results[ticket_id] = self.results[ticket_id].model_copy(update={"packet": packet})
        return packet

    def list_pending(self, timeout=None):
        if self.list_error:
            raise self.list_error
        return [{"ticket_id": t, "customer_id": "CUST-1001", "tool": r.pending["tool"], "tier": r.pending["tier"]}
                for t, r in self.results.items() if r.status == "awaiting_approval"]

    def list_awaiting_outcome(self, timeout=None):
        return [{"ticket_id": t, "customer_id": "CUST-1002", "reason": r.packet.reason}
                for t, r in self.results.items() if r.status == "escalated" and r.packet.outcome is None]

    def reconcile_finishes(self):
        self.reconciled += 1
        return 0

    def run_info(self, ticket_id):
        return {"writes": [{"tool": "send_reply", "args": {"text": "We refunded the duplicate charge."}}],
                "finish": {"disposition": "resolved", "agent_seconds": 4.2, "total_seconds": 31.0, "cost_usd": 0.0012}}


@pytest.fixture
def settings(tmp_path, monkeypatch):
    s = make_settings(tmp_path)
    monkeypatch.setattr(ui_helpers, "get_settings", lambda: s)
    return s


@pytest.fixture
def fake(settings, monkeypatch):
    def install(**kw):
        svc = FakeService(**kw)
        monkeypatch.setattr(ui_helpers, "get_service", lambda: svc)
        return svc

    return install


def texts(elements) -> list[str]:
    return [e.value for e in elements]


def button(at, label):
    return next(b for b in at.button if b.label == label)


def chat() -> AppTest:
    at = AppTest.from_file(CHAT, default_timeout=TIMEOUT).run()
    assert not at.exception
    return at


def submit(text="I was charged twice."):
    at = chat()
    at.text_area(key="ticket_text").input(text)
    button(at, "Run ticket").click().run()
    assert not at.exception
    return at

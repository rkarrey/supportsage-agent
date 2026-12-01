"""Task 13: pure metrics over audit events (cost, percentiles, supervisor signals, run summaries)."""

from dataclasses import replace

import pytest

from supportsage_agent.config import Settings
from supportsage_agent.metrics import Signals, compute_signals, cost_usd, percentile, recent_runs, summarize_runs

SETTINGS = Settings()


def ev(kind, ticket_id, **data):
    return {"ts": "2026-11-30T00:00:00+00:00", "type": kind, "ticket_id": ticket_id, **data}


def finished(ticket_id, disposition="resolved", agent=1.0, total=2.0, cost=0.0, tokens_in=0, tokens_out=0):
    return ev("ticket_finished", ticket_id, disposition=disposition, agent_seconds=agent, total_seconds=total,
              tokens_in=tokens_in, tokens_out=tokens_out, cost_usd=cost)


def ticket(ticket_id, disposition="resolved", *, tools=(), approvals=(), low_confidence=False, reason="r", **fin):
    """The events of one finished ticket: start, tool calls (ok flags), approvals (actions), escalation, finish."""
    out = [ev("ticket_started", ticket_id, customer_id="CUST-1")]
    out += [ev("tool_call", ticket_id, name="search_kb", ok=ok, attempts=1, error=None) for ok in tools]
    out += [ev("approval", ticket_id, action=a, tool="send_reply", tier=2, edited=a == "edit") for a in approvals]
    if disposition == "escalated":
        out.append(ev("escalation", ticket_id, reason=reason, low_confidence=low_confidence, packet={}))
    out.append(finished(ticket_id, disposition, **fin))
    return out


# ---- cost ----


def test_cost_uses_config_prices():
    s = replace(SETTINGS, price_in_per_mtok=0.5, price_out_per_mtok=2.0)
    assert cost_usd(1_000_000, 0, s) == pytest.approx(0.5)
    assert cost_usd(0, 1_000_000, s) == pytest.approx(2.0)
    assert cost_usd(2000, 500, s) == pytest.approx(2000 / 1e6 * 0.5 + 500 / 1e6 * 2.0)
    assert cost_usd(2000, 500, replace(SETTINGS, price_in_per_mtok=0.0, price_out_per_mtok=0.0)) == 0.0


# ---- percentiles ----


def test_percentiles():
    assert percentile([], 50) == 0.0
    assert percentile([7.0], 0) == 7.0 and percentile([7.0], 95) == 7.0 and percentile([7.0], 100) == 7.0
    values = [4.0, 1.0, 3.0, 2.0, 5.0]  # unsorted on purpose
    assert percentile(values, 0) == 1.0
    assert percentile(values, 100) == 5.0
    assert percentile(values, 50) == 3.0
    assert percentile(values, 25) == 2.0
    assert percentile(values, 95) == pytest.approx(4.8)  # rank 3.8: 4 + 0.8 * (5 - 4)
    assert percentile([10.0, 20.0], 50) == pytest.approx(15.0)  # interpolation between the two ranks
    assert percentile(list(map(float, range(1, 101))), 95) == pytest.approx(95.05)
    assert values == [4.0, 1.0, 3.0, 2.0, 5.0]  # the input is not sorted in place
    with pytest.raises(ValueError):
        percentile(values, 101)
    with pytest.raises(ValueError):
        percentile(values, -1)


# ---- signals ----


def test_signals_use_only_last_20_tickets():
    events = []
    for i in range(10):  # ten old escalated tickets with failed tools, outside the window
        events += ticket(f"OLD-{i}", "escalated", tools=[False, False], approvals=["reject"], low_confidence=True)
    for i in range(20):  # twenty newer tickets, all resolved and clean
        events += ticket(f"NEW-{i}", tools=[True], approvals=["approve"])
    sig = compute_signals(events, SETTINGS)
    assert isinstance(sig, Signals)
    assert sig.tickets == 20
    assert sig.escalation_rate == 0.0 and sig.tool_failure_rate == 0.0
    assert sig.low_confidence_rate == 0.0 and sig.override_rate == 0.0
    assert sig.warnings == []
    wider = compute_signals(events, replace(SETTINGS, signal_window=25))
    assert wider.tickets == 25 and wider.escalation_rate == pytest.approx(5 / 25)


def test_window_is_ordered_by_finish_not_start():
    """A ticket started early but finished last is among the most recent."""
    early = ticket("EARLY", "escalated")
    events = early[:1]  # started first
    for i in range(20):
        events += ticket(f"T-{i}")
    events += early[1:]  # finished last
    sig = compute_signals(events, SETTINGS)
    assert sig.tickets == 20 and sig.escalation_rate == pytest.approx(1 / 20)


def test_unfinished_tickets_are_excluded():
    events = ticket("DONE")
    events += [ev("ticket_started", "WAITING", customer_id="C"), ev("tool_call", "WAITING", name="get_account", ok=False, attempts=3),
               ev("approval", "WAITING", action="reject", tool="send_reply", tier=2, edited=False)]
    sig = compute_signals(events, SETTINGS)
    assert sig.tickets == 1
    assert sig.tool_failure_rate == 0.0 and sig.override_rate == 0.0


def test_override_rate_counts_edit_and_reject():
    events = ticket("A", approvals=["approve", "edit"]) + ticket("B", approvals=["reject", "approve"])
    sig = compute_signals(events, replace(SETTINGS, warn_override=0.9))
    assert sig.override_rate == pytest.approx(2 / 4)
    events += ticket("C", approvals=["approve", "approve"])
    assert compute_signals(events, SETTINGS).override_rate == pytest.approx(2 / 6)


def test_low_confidence_rate_counts_only_low_confidence_escalations():
    events = (ticket("A", "escalated", low_confidence=True) + ticket("B", "escalated", low_confidence=False)
              + ticket("C") + ticket("D"))
    sig = compute_signals(events, SETTINGS)
    assert sig.escalation_rate == pytest.approx(2 / 4)
    assert sig.low_confidence_rate == pytest.approx(1 / 4)


def test_tool_failure_rate_counts_tool_calls_of_window_tickets():
    events = ticket("A", tools=[True, False, True]) + ticket("B", tools=[True])
    assert compute_signals(events, SETTINGS).tool_failure_rate == pytest.approx(1 / 4)


def test_warning_when_threshold_crossed_and_none_otherwise():
    # 5 tickets: 3 escalated (0.6), 3 of 20 tool calls failed (0.15), 2 low-confidence escalations (0.4),
    # 2 of 5 approvals overridden (0.4); the thresholds below sit exactly on those rates
    at = (ticket("A", "escalated", low_confidence=True, tools=[False] * 3 + [True] * 7, approvals=["edit", "approve"])
          + ticket("B", "escalated", low_confidence=True, tools=[True] * 10, approvals=["reject", "approve", "approve"])
          + ticket("C") + ticket("D") + ticket("E", "escalated", low_confidence=False))
    s = replace(SETTINGS, warn_escalation=0.6, warn_tool_failure=0.15, warn_low_confidence=0.4, warn_override=0.4)
    sig = compute_signals(at, s)
    assert (sig.escalation_rate, sig.tool_failure_rate, sig.low_confidence_rate, sig.override_rate) == pytest.approx(
        (0.6, 0.15, 0.4, 0.4))
    assert sig.warnings == []  # exactly at the threshold: no warning

    above = replace(s, warn_escalation=0.5, warn_tool_failure=0.1, warn_low_confidence=0.3, warn_override=0.3)
    sig = compute_signals(at, above)
    assert sig.warnings == [
        "escalation rate 60% is above the 50% threshold",
        "tool failure rate 15% is above the 10% threshold",
        "low-confidence rate 40% is above the 30% threshold",
        "reviewer override rate 40% is above the 30% threshold",
    ]
    only_esc = replace(s, warn_escalation=0.5)
    assert compute_signals(at, only_esc).warnings == ["escalation rate 60% is above the 50% threshold"]


def test_default_thresholds_warn_on_a_bad_window():
    events = []
    for i in range(10):
        events += ticket(f"R-{i}")
    for i in range(10, 20):
        events += ticket(f"E-{i}", "escalated")
    assert compute_signals(events, SETTINGS).warnings == []  # 50% is exactly the default threshold
    events += ticket("E-20", "escalated")  # pushes R-0 out of the window: 11 of 20
    assert compute_signals(events, SETTINGS).warnings == ["escalation rate 55% is above the 50% threshold"]


def test_empty_log_gives_zero_rates_no_warnings():
    for events in ([], [ev("ticket_started", "A", customer_id="C")]):
        sig = compute_signals(events, SETTINGS)
        assert sig == Signals(escalation_rate=0.0, tool_failure_rate=0.0, low_confidence_rate=0.0, override_rate=0.0,
                              tickets=0, warnings=[])
    assert compute_signals(ticket("A"), replace(SETTINGS, signal_window=0)).tickets == 0


def test_malformed_events_are_skipped():
    events = [
        "not a dict", None, 42, {}, {"type": "ticket_finished"},  # no ticket id
        {"type": "ticket_finished", "ticket_id": "X", "disposition": "maybe"},  # unknown disposition
        {"type": "ticket_finished", "ticket_id": 7, "disposition": "resolved"},  # ticket id not a string
        ev("tool_call", "A", name="search_kb"),  # no ok flag
        ev("tool_call", "A", name="search_kb", ok="no"),  # ok not a bool
        ev("approval", "A", tool="send_reply"),  # no action
        ev("escalation", "A", reason="r"),  # no low_confidence
        ev("ticket_finished", "A", disposition="resolved", agent_seconds="slow", total_seconds=None, cost_usd="x"),
    ] + ticket("B", tools=[False], approvals=["edit"])
    sig = compute_signals(events, SETTINGS)
    assert sig.tickets == 2
    assert sig.tool_failure_rate == 1.0 and sig.override_rate == 1.0 and sig.low_confidence_rate == 0.0
    summary = summarize_runs(events)
    assert summary["resolved"] == 2
    assert summary["agent_p50"] == 1.0  # A's non-numeric timings are left out
    runs = recent_runs(events)
    assert [r["ticket_id"] for r in runs] == ["B", "A"]
    assert runs[1]["agent_seconds"] is None and runs[1]["cost_usd"] is None


# ---- run summaries ----


def test_cost_per_resolved_excludes_escalated_tickets():
    events = (ticket("A", cost=0.002) + ticket("B", cost=0.004)
              + ticket("C", "escalated", cost=0.5) + ticket("D", "escalated", cost=0.25))
    s = summarize_runs(events)
    assert s["resolved"] == 2 and s["escalated"] == 2
    assert s["cost_per_resolved"] == pytest.approx(0.003)
    assert s["escalated_cost_total"] == pytest.approx(0.75)
    only_escalated = summarize_runs(ticket("C", "escalated", cost=0.5))
    assert only_escalated["cost_per_resolved"] is None and only_escalated["resolved"] == 0


def test_summarize_latency_percentiles_and_empty_log():
    events = []
    for i, (agent, total) in enumerate([(1.0, 10.0), (2.0, 20.0), (3.0, 30.0), (4.0, 40.0), (5.0, 50.0)]):
        events += ticket(f"T-{i}", "escalated" if i % 2 else "resolved", agent=agent, total=total)
    s = summarize_runs(events)
    assert s["agent_p50"] == 3.0 and s["agent_p95"] == pytest.approx(4.8)
    assert s["total_p50"] == 30.0 and s["total_p95"] == pytest.approx(48.0)
    assert summarize_runs([]) == {
        "resolved": 0, "escalated": 0, "cost_per_resolved": None, "escalated_cost_total": 0.0,
        "agent_p50": 0.0, "agent_p95": 0.0, "total_p50": 0.0, "total_p95": 0.0,
    }


def test_recent_runs_order_limit_and_shape():
    events = []
    for i in range(7):
        events += ticket(f"T-{i}", "escalated" if i == 6 else "resolved", reason="weak evidence", tools=[True, False],
                         agent=float(i), total=float(i) * 10, cost=0.001 * i)
    events.append(ev("ticket_started", "OPEN", customer_id="C"))  # unfinished: never listed
    runs = recent_runs(events)
    assert [r["ticket_id"] for r in runs] == ["T-6", "T-5", "T-4", "T-3", "T-2"]
    assert runs[0] == {
        "ticket_id": "T-6", "disposition": "escalated", "reason": "weak evidence", "agent_seconds": 6.0,
        "total_seconds": 60.0, "cost_usd": pytest.approx(0.006),
        "tool_trace": [{"name": "search_kb", "ok": True, "attempts": 1}, {"name": "search_kb", "ok": False, "attempts": 1}],
    }
    assert runs[1]["reason"] == "" and runs[1]["disposition"] == "resolved"
    assert [r["ticket_id"] for r in recent_runs(events, limit=2)] == ["T-6", "T-5"]
    assert recent_runs(events, limit=0) == [] and recent_runs([]) == []

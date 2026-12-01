"""Pure computations over audit events (spec 5.6 and 5.8; ruling R16): cost, latency percentiles, the supervisor
panel's signals and run summaries.

A ticket is *finished* when the log holds its `ticket_finished` event; tickets are ordered by the position of that
event. Unfinished tickets (still running or awaiting approval) are never counted. Every function here is total: a
malformed event (not a dict, a missing or mistyped field) is skipped, never raised on.
"""

from __future__ import annotations

import math
from typing import Any

from pydantic import BaseModel

__all__ = ["Signals", "compute_signals", "cost_usd", "percentile", "recent_runs", "summarize_runs"]

DISPOSITIONS = ("resolved", "escalated")
OVERRIDES = ("edit", "reject")


def cost_usd(tokens_in: int, tokens_out: int, settings) -> float:
    """Dollar cost of a token count at the configured prices (per million tokens)."""
    return tokens_in / 1e6 * settings.price_in_per_mtok + tokens_out / 1e6 * settings.price_out_per_mtok


def percentile(values: list[float], p: float) -> float:
    """The p-th percentile (0 to 100) with linear interpolation between the closest ranks (numpy's default).
    An empty list gives 0.0."""
    if not 0 <= p <= 100:
        raise ValueError(f"percentile must be between 0 and 100, got {p}")
    if not values:
        return 0.0
    xs = sorted(values)
    rank = (len(xs) - 1) * p / 100
    lo = math.floor(rank)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (rank - lo)


class Signals(BaseModel):
    escalation_rate: float
    tool_failure_rate: float
    low_confidence_rate: float
    override_rate: float
    tickets: int  # finished tickets in the window
    warnings: list[str]


# ---- reading the log ----


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def _valid(event: Any) -> bool:
    return isinstance(event, dict) and isinstance(event.get("type"), str) and isinstance(event.get("ticket_id"), str)


def _finished(events: list) -> list[dict]:
    """The `ticket_finished` events in log order, one per ticket (the first one counts)."""
    seen: set[str] = set()
    out = []
    for e in events:
        if _valid(e) and e["type"] == "ticket_finished" and e.get("disposition") in DISPOSITIONS:
            if e["ticket_id"] not in seen:
                seen.add(e["ticket_id"])
                out.append(e)
    return out


def _by_ticket(events: list, ticket_ids: set[str]) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {t: [] for t in ticket_ids}
    for e in events:
        if _valid(e) and e["ticket_id"] in grouped:
            grouped[e["ticket_id"]].append(e)
    return grouped


def _of(events: list[dict], kind: str) -> list[dict]:
    return [e for e in events if e["type"] == kind]


def _rate(part: int, whole: int) -> float:
    return part / whole if whole else 0.0


# ---- supervisor signals ----

_LABELS = (
    ("escalation_rate", "escalation", "warn_escalation"),
    ("tool_failure_rate", "tool failure", "warn_tool_failure"),
    ("low_confidence_rate", "low-confidence", "warn_low_confidence"),
    ("override_rate", "reviewer override", "warn_override"),
)


def compute_signals(events: list[dict], settings) -> Signals:
    """The four supervisor signals over the last `settings.signal_window` finished tickets, with a warning for
    each rate strictly above its threshold."""
    window = max(int(settings.signal_window), 0)
    finished = _finished(events or [])
    recent = finished[-window:] if window else []
    grouped = _by_ticket(events or [], {f["ticket_id"] for f in recent})
    own = [e for evs in grouped.values() for e in evs]

    tool_calls = [e for e in _of(own, "tool_call") if isinstance(e.get("ok"), bool)]
    approvals = [e for e in _of(own, "approval") if isinstance(e.get("action"), str)]
    low_conf = {e["ticket_id"] for e in _of(own, "escalation") if e.get("low_confidence") is True}
    n = len(recent)
    rates = {
        "escalation_rate": _rate(sum(f["disposition"] == "escalated" for f in recent), n),
        "tool_failure_rate": _rate(sum(not e["ok"] for e in tool_calls), len(tool_calls)),
        "low_confidence_rate": _rate(len(low_conf), n),
        "override_rate": _rate(sum(e["action"] in OVERRIDES for e in approvals), len(approvals)),
    }
    warnings = []
    for key, label, setting in _LABELS:
        threshold = float(getattr(settings, setting))
        if rates[key] > threshold:
            warnings.append(f"{label} rate {rates[key]:.0%} is above the {threshold:.0%} threshold")
    return Signals(**rates, tickets=n, warnings=warnings)


# ---- run summaries ----


def summarize_runs(events: list[dict]) -> dict:
    """Counts, cost per resolved ticket (escalated tickets are reported separately, never as resolved) and
    p50/p95 latency, agent time and total time, over every finished ticket."""
    finished = _finished(events or [])
    resolved = [f for f in finished if f["disposition"] == "resolved"]
    escalated = [f for f in finished if f["disposition"] == "escalated"]
    resolved_costs = [c for c in (_number(f.get("cost_usd")) for f in resolved) if c is not None]
    escalated_costs = [c for c in (_number(f.get("cost_usd")) for f in escalated) if c is not None]
    agent = [v for v in (_number(f.get("agent_seconds")) for f in finished) if v is not None]
    total = [v for v in (_number(f.get("total_seconds")) for f in finished) if v is not None]
    return {
        "resolved": len(resolved),
        "escalated": len(escalated),
        "cost_per_resolved": sum(resolved_costs) / len(resolved_costs) if resolved_costs else None,
        "escalated_cost_total": sum(escalated_costs),
        "agent_p50": percentile(agent, 50),
        "agent_p95": percentile(agent, 95),
        "total_p50": percentile(total, 50),
        "total_p95": percentile(total, 95),
    }


def recent_runs(events: list[dict], limit: int = 5) -> list[dict]:
    """The most recent finished tickets, newest first, for the supervisor panel: disposition, escalation reason,
    timings, cost and the tool trace (name, ok, attempts) from the audit log."""
    if limit <= 0:
        return []
    finished = _finished(events or [])[-limit:][::-1]
    grouped = _by_ticket(events or [], {f["ticket_id"] for f in finished})
    runs = []
    for f in finished:
        own = grouped[f["ticket_id"]]
        reasons = [e["reason"] for e in _of(own, "escalation") if isinstance(e.get("reason"), str)]
        trace = [
            {"name": e.get("name"), "ok": e["ok"], "attempts": e.get("attempts")}
            for e in _of(own, "tool_call") if isinstance(e.get("ok"), bool)
        ]
        runs.append({
            "ticket_id": f["ticket_id"],
            "disposition": f["disposition"],
            "reason": reasons[-1] if reasons else "",
            "agent_seconds": _number(f.get("agent_seconds")),
            "total_seconds": _number(f.get("total_seconds")),
            "cost_usd": _number(f.get("cost_usd")),
            "tool_trace": trace,
        })
    return runs

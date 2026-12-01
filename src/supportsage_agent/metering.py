"""Graph-side metering (spec 5.8; ruling R16): node timings and token counts in the `metrics` state key, and the
one `ticket_finished` audit event per ticket.

`metrics` is `{"node_seconds": {node: seconds}, "tokens_in": int, "tokens_out": int}`. Each completed node
execution adds its duration (a node that pauses at `interrupt()` adds nothing; it runs again from its start on
resume), so the sum is the agent's own time and never includes a human's wait.
"""

from __future__ import annotations

import functools
import inspect
import math
from collections.abc import Callable
from typing import Any

from .audit import AuditLog
from .metrics import cost_usd

FINISH_EVENT = "ticket_finished"
FINAL_STATUSES = ("resolved", "escalated")


def empty_metrics() -> dict:
    return {"node_seconds": {}, "tokens_in": 0, "tokens_out": 0}


def _metrics(value: Any) -> dict:
    m = value if isinstance(value, dict) else {}
    seconds = m.get("node_seconds") if isinstance(m.get("node_seconds"), dict) else {}
    return {"node_seconds": dict(seconds), "tokens_in": _count(m.get("tokens_in")), "tokens_out": _count(m.get("tokens_out"))}


def _count(value: Any) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 0


def usage(response: Any) -> tuple[int, int]:
    """(input, output) tokens from a chat response's `usage_metadata`; anything missing counts as 0."""
    meta = getattr(response, "usage_metadata", None)
    if not isinstance(meta, dict):
        return 0, 0
    return _count(meta.get("input_tokens")), _count(meta.get("output_tokens"))


def add_usage(metrics: Any, response: Any) -> dict:
    """A copy of `metrics` with the response's tokens added."""
    m = _metrics(metrics)
    tokens_in, tokens_out = usage(response)
    m["tokens_in"] += tokens_in
    m["tokens_out"] += tokens_out
    return m


def structured_parts(out: Any) -> tuple[Any, Any, Exception | None]:
    """(raw response, parsed value, parsing error) from a `with_structured_output(..., include_raw=True)` result.
    A result without the raw response (a plain parsed value) gives (None, out, None)."""
    if isinstance(out, dict) and "raw" in out and "parsed" in out:
        error = out.get("parsing_error")
        if error is not None and not isinstance(error, Exception):
            error = ValueError("structured output could not be parsed")
        return out["raw"], out["parsed"], error
    return None, out, None


def metered(name: str, node: Callable, timer: Callable[[], float]) -> Callable:
    """Wrap a node so each completed execution adds its duration to `metrics.node_seconds[name]`. The node's own
    `metrics` update (token counts) is the base when it returns one. An exception (including LangGraph's
    interrupt) propagates unchanged and records nothing."""

    def finish(state: dict, update: Any, started: float) -> Any:
        if not isinstance(update, dict):
            return update  # a Command or None: left as it is
        m = _metrics(update.get("metrics", state.get("metrics")))
        elapsed = max(timer() - started, 0.0)
        m["node_seconds"][name] = m["node_seconds"].get(name, 0.0) + elapsed
        return {**update, "metrics": m}

    if inspect.iscoroutinefunction(node):
        @functools.wraps(node)
        async def run_async(state):
            started = timer()
            return finish(state, await node(state), started)

        return run_async

    @functools.wraps(node)
    def run_sync(state):
        started = timer()
        return finish(state, node(state), started)

    return run_sync


def finish_event(audit: AuditLog, ticket_id: str) -> dict | None:
    """The audit log's `ticket_finished` event for this ticket, if any."""
    return next((e for e in audit.read() if e.get("type") == FINISH_EVENT and e.get("ticket_id") == ticket_id), None)


def record_finish(audit: AuditLog, state: dict, settings, now: float) -> bool:
    """Append the ticket's one `ticket_finished` event, if its status is final and none is logged yet.
    Returns True when the event was written."""
    ticket_id = (state.get("ticket") or {}).get("ticket_id")
    status = state.get("status")
    if not ticket_id or status not in FINAL_STATUSES or finish_event(audit, ticket_id):
        return False
    m = _metrics(state.get("metrics"))
    agent_seconds = float(sum(v for v in m["node_seconds"].values() if isinstance(v, (int, float)) and math.isfinite(v)))
    started = state.get("started_at")
    valid_start = isinstance(started, (int, float)) and not isinstance(started, bool) and math.isfinite(started)
    total_seconds = max(now - started, agent_seconds) if valid_start else agent_seconds
    audit.append(
        FINISH_EVENT, ticket_id,
        disposition=status,
        agent_seconds=round(agent_seconds, 6),
        total_seconds=round(total_seconds, 6),
        tokens_in=m["tokens_in"],
        tokens_out=m["tokens_out"],
        cost_usd=cost_usd(m["tokens_in"], m["tokens_out"], settings),
    )
    return True

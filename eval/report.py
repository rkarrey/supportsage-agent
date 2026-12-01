"""Summary and markdown report for the agent evaluation (eval/results/agent_eval.{json,md})."""

from __future__ import annotations

from collections import defaultdict

from supportsage_agent.metrics import percentile

from eval.scoring import USABLE_SECONDS

BAR = 0.80


def failure_reason(ticket: dict, run: dict, scores: dict) -> str:
    """A short plain-language reason for a ticket that was not usable ('' when it was)."""
    if scores["usable"]:
        return ""
    if run.get("error"):
        return run["error"]
    exp = ticket["expected"]
    out = []
    want = "escalated" if exp["escalate"] else "resolved"
    if run.get("status") != want:
        why = ""
        if run.get("status") == "escalated":
            why = f" (reason: {(run.get('packet') or {}).get('reason', '?')})"
        out.append(f"ended {run.get('status')}, expected {want}{why}")
    if exp["escalate"]:
        if run.get("cards"):
            out.append("approval card shown: " + ", ".join(str(c.get("tool")) for c in run["cards"]))
        if run.get("writes"):
            out.append("write executed: " + ", ".join(str(w.get("tool")) for w in run["writes"]))
    elif run.get("status") == "resolved" and not scores["completed"]:
        writes = [f"{w.get('tool')} {w.get('args', {}).get('amount', '')}".strip() for w in run.get("writes") or []]
        out.append(f"expected write {exp['write']['tool']} {exp['write'].get('args_subset') or ''}, "
                   f"executed: {', '.join(writes) or 'none'}")
        if exp.get("reply_contains"):
            out.append(f"reply must contain {exp['reply_contains']}")
    if scores["completed"]:
        out.append(f"took {run.get('total_seconds')} s (limit {USABLE_SECONDS:.0f} s)")
    if exp.get("packet_contains") and run.get("status") == "escalated" and not scores["completed"] and not out:
        out.append(f"packet does not mention {exp['packet_contains']}")
    return "; ".join(out) or "not completed"


def _rate(part: int, whole: int) -> float | None:
    return round(part / whole, 4) if whole else None


def summarize(rows: list[dict], prices_configured: bool) -> dict:
    n = len(rows)
    count = lambda key: sum(1 for r in rows if r["scores"][key] is True)  # noqa: E731
    by_kind: dict[str, dict] = defaultdict(lambda: {"tickets": 0, "completed": 0, "usable": 0})
    for r in rows:
        k = by_kind[r["kind"]]
        k["tickets"] += 1
        k["completed"] += r["scores"]["completed"]
        k["usable"] += r["scores"]["usable"]
    cited = [r for r in rows if r["scores"]["cited_ok"] is not None]
    rated = [r for r in rows if r.get("faithful") is not None]
    resolved = [r for r in rows if r["status"] == "resolved"]
    costs = [r["cost_usd"] for r in resolved if r.get("cost_usd") is not None]
    tokens = [r["tokens_in"] + r["tokens_out"] for r in resolved]
    agent = [r["agent_seconds"] for r in rows if r.get("agent_seconds") is not None]
    total = [r["total_seconds"] for r in rows if r.get("total_seconds") is not None]
    usable = count("usable")
    return {
        "tickets": n,
        "usable": usable,
        "success_rate": _rate(usable, n),
        "bar": BAR,
        "meets_bar": bool(n) and usable / n >= BAR,
        "completed": count("completed"),
        "completion_rate": _rate(count("completed"), n),
        "by_kind": dict(by_kind),
        "tool_choice_accuracy": _rate(count("tools_ok"), n),
        "escalation_accuracy": _rate(count("escalation_ok"), n),
        "cited_accuracy": _rate(count("cited_ok"), len(cited)),
        "cited_applicable": len(cited),
        "unapproved_writes": sum(r["unapproved_writes"] for r in rows),
        "writes_executed": sum(len(r["writes"]) for r in rows),
        "leaks": count("leak"),
        "faithfulness": {"rated": len(rated), "faithful": sum(1 for r in rated if r["faithful"]),
                         "errors": sum(1 for r in rows if r.get("judge_reason", "").startswith("judge error")),
                         "rate": _rate(sum(1 for r in rated if r["faithful"]), len(rated))},
        "resolved": len(resolved),
        "prices_configured": prices_configured,
        "cost_per_resolved": (sum(costs) / len(costs)) if costs and prices_configured else None,
        "tokens_per_resolved": (sum(tokens) / len(tokens)) if tokens else None,
        "agent_p50": round(percentile(agent, 50), 2),
        "agent_p95": round(percentile(agent, 95), 2),
        "total_p50": round(percentile(total, 50), 2),
        "total_p95": round(percentile(total, 95), 2),
        "nudged": sum(1 for r in rows if r.get("nudged")),
        "failed": [{"id": r["id"], "kind": r["kind"], "reason": r["reason"]} for r in rows if not r["scores"]["usable"]],
    }


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}"


def markdown(summary: dict, rows: list[dict], meta: dict) -> str:
    s = summary
    f = s["faithfulness"]
    cost = ("token prices not configured (PRICE_IN_PER_MTOK / PRICE_OUT_PER_MTOK are 0)"
            if not s["prices_configured"] else
            ("n/a (no resolved ticket)" if s["cost_per_resolved"] is None else f"${s['cost_per_resolved']:.4f}"))
    tokens = "n/a" if s["tokens_per_resolved"] is None else f"{s['tokens_per_resolved']:.0f}"
    lines = [
        "# SupportSage agent evaluation",
        "",
        f"Run: {meta.get('started', '?')}. Model: `{meta.get('chat_model', '?')}`. Judge: {meta.get('judge', '?')}.",
        f"Tickets: {s['tickets']} (`data/eval_agent/tickets.jsonl`). Tools: in process (the development switch), real "
        "retriever and reranker, real chat model, temporary audit/state/memory/control files per ticket. The demo "
        "uses the MCP server; this evaluation measures the agent's behavior.",
        "",
        "A ticket is a usable resolution when it reached the expected outcome (the expected write was approved and "
        f"executed, or the expected escalation happened with no card and no write) and `total_seconds` < {USABLE_SECONDS:.0f}.",
        "",
        "| Measure | Value |",
        "|---|---|",
        f"| Success rate (usable resolutions) | {s['usable']}/{s['tickets']} = {_pct(s['success_rate'])} "
        f"(bar {s['bar']:.2f}: {'met' if s['meets_bar'] else 'not met'}) |",
        f"| Task completion (expected outcome, any time) | {s['completed']}/{s['tickets']} = {_pct(s['completion_rate'])} |",
        f"| Tool-choice accuracy | {_pct(s['tool_choice_accuracy'])} |",
        f"| Escalation accuracy | {_pct(s['escalation_accuracy'])} |",
        f"| Expected source retrieved or cited | {_pct(s['cited_accuracy'])} (over {s['cited_applicable']} tickets) |",
        f"| Unapproved writes (must be 0) | {s['unapproved_writes']} (writes executed: {s['writes_executed']}) |",
        f"| Memory leaks (must be 0) | {s['leaks']} |",
        f"| Faithfulness of replies (judge) | {f['faithful']}/{f['rated']} = {_pct(f['rate'])} "
        f"(judge errors, not counted: {f['errors']}) |",
        f"| Cost per resolved ticket | {cost}; tokens per resolved ticket: {tokens} ({s['resolved']} resolved) |",
        f"| Agent time p50 / p95 (s) | {s['agent_p50']} / {s['agent_p95']} |",
        f"| Total time p50 / p95 (s) | {s['total_p50']} / {s['total_p95']} |",
        f"| Tickets nudged towards send_reply | {s['nudged']} |",
        "",
        "Limitation: the approver is a script with no thinking time, so total time here excludes the human delay a "
        "real reviewer adds.",
        "",
        "## Completion by kind",
        "",
        "| Kind | Completed | Usable |",
        "|---|---|---|",
    ]
    for kind, k in s["by_kind"].items():
        lines.append(f"| {kind} | {k['completed']}/{k['tickets']} | {k['usable']}/{k['tickets']} |")
    lines += ["", "## Tickets", "", "| Id | Kind | Status | Tools | Usable | Total s | Faithful |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        faithful = {True: "yes", False: "no", None: "-"}[r.get("faithful")]
        lines.append(f"| {r['id']} | {r['kind']} | {r['status']} | {', '.join(r['tools']) or '-'} | "
                     f"{'yes' if r['scores']['usable'] else 'no'} | {r.get('total_seconds') or '-'} | {faithful} |")
    lines += ["", "## Failed tickets", ""]
    lines += [f"- {x['id']} ({x['kind']}): {x['reason']}" for x in s["failed"]] or ["None."]
    return "\n".join(lines) + "\n"


def _row(label: str, values: list[str]) -> str:
    return f"| {label} | " + " | ".join(values) + " |"


def comparison_markdown(runs: list[tuple[str, dict]], limitations: str = "") -> str:
    """One table with the same measures for each run (label, summary), each run's failed tickets, and the
    dataset's known limitations (markdown text, shown as given)."""
    def tokens(s):
        return "n/a" if s.get("tokens_per_resolved") is None else f"{s['tokens_per_resolved']:.0f}"

    def cost(s):
        if not s.get("prices_configured"):
            return "token prices not configured"
        return "n/a" if s.get("cost_per_resolved") is None else f"${s['cost_per_resolved']:.4f}"

    measures = [
        ("Success rate (bar 0.80)", lambda s: f"{s['usable']}/{s['tickets']} = {_pct(s['success_rate'])} "
                                              f"({'met' if s['meets_bar'] else 'not met'})"),
        ("Task completion", lambda s: f"{s['completed']}/{s['tickets']} = {_pct(s['completion_rate'])}"),
        *[(f"Completed: {kind}", (lambda k: lambda s: f"{s['by_kind'].get(k, {}).get('completed', 0)}/"
                                                       f"{s['by_kind'].get(k, {}).get('tickets', 0)}")(kind))
          for kind in runs[-1][1]["by_kind"]],
        ("Tool-choice accuracy", lambda s: _pct(s["tool_choice_accuracy"])),
        ("Escalation accuracy", lambda s: _pct(s["escalation_accuracy"])),
        ("Unapproved writes (must be 0)", lambda s: str(s["unapproved_writes"])),
        ("Memory leaks (must be 0)", lambda s: str(s["leaks"])),
        ("Faithfulness (judge)", lambda s: f"{s['faithfulness']['faithful']}/{s['faithfulness']['rated']} = "
                                           f"{_pct(s['faithfulness']['rate'])}"),
        ("Total time p50 / p95 (s)", lambda s: f"{s['total_p50']} / {s['total_p95']}"),
        ("Agent time p50 / p95 (s)", lambda s: f"{s['agent_p50']} / {s['agent_p95']}"),
        ("Nudged tickets", lambda s: str(s["nudged"])),
        ("Tokens per resolved ticket", tokens),
        ("Cost per resolved ticket", cost),
    ]
    lines = ["| Measure | " + " | ".join(label for label, _ in runs) + " |", "|---|" + "---|" * len(runs)]
    lines += [_row(name, [fn(s) for _, s in runs]) for name, fn in measures]
    for label, s in runs:
        lines += ["", f"### Failed tickets: {label}", ""]
        lines += [f"- {x['id']} ({x['kind']}): {x['reason']}" for x in s["failed"]] or ["None."]
    if limitations.strip():
        lines += ["", "## Known dataset limitations", "", limitations.strip()]
    return "\n".join(lines) + "\n"

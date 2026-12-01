"""Run the 24-ticket agent evaluation (spec 5.9, ruling R20).

    uv run python eval/run_agent_eval.py [--limit N] [--only EV-03,EV-07] [--no-judge]

The retriever (index, BM25, reranker) is built once and warmed with one search. Each ticket then runs in its own
temporary directory (audit log, checkpointer, memory and control files), with in-process tools, the real retriever
and the real chat model, through `AgentService`: the ticket's memory facts are seeded first, the
`SUPPORTSAGE_FAIL_GET_ACCOUNT` flag is set for that ticket only, and a scripted approver answers every approval card.
Tickets run one after another with a bounded time each. Results go to `eval/results/agent_eval.{json,md}`; the
temporary directory is removed at the end. The judge model rates only the faithfulness of a reply to the retrieved
passages (plus the account data and the customer's memory facts the agent saw).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import tempfile
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # run as a script: make `eval` importable
    sys.path.insert(0, str(ROOT))

from supportsage_agent.agent import Decision  # noqa: E402
from supportsage_agent.audit import AuditLog  # noqa: E402
from supportsage_agent.memory import CustomerMemory  # noqa: E402
from supportsage_agent.service import AgentService  # noqa: E402

from eval.report import comparison_markdown, failure_reason, markdown, summarize  # noqa: E402
from eval.scoring import extract_run, score_ticket  # noqa: E402

DATASET = ROOT / "data" / "eval_agent" / "tickets.jsonl"
FAIL_FLAG = "SUPPORTSAGE_FAIL_GET_ACCOUNT"
MAX_CARDS = 5  # a ticket that keeps proposing writes is stopped here (it stays awaiting approval: not completed)
JUDGE_PROMPT = (
    "You check a customer-support reply against the context the support agent had (the customer's message, "
    "knowledge-base passages, the customer's account record and saved notes about the customer). Answer yes if every factual claim in the reply "
    "is supported by the context. Greetings, apologies, offers of more help, and statements about the action being "
    "taken (for example 'I have issued the refund') need no support. Answer no if any factual claim is unsupported "
    'or contradicted. Reply with JSON only: {"faithful": "yes" or "no", "reason": "<one line>"}'
)

Judge = Callable[[str, str], tuple[bool, str]]


def load_tickets(path: Path = DATASET) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# ---- the scripted approver ----

def approver_decision(ticket: dict, card: dict, state: dict) -> Decision:
    """The ticket's scripted action goes to the first card for the expected write's tool (any card when no write is
    expected). After that card, later cards get the `then` action when one is given; every other card is approved."""
    approver = ticket["approver"]
    write = ticket["expected"].get("write")
    target = approver.get("tool") or (write or {}).get("tool")
    if not state.get("applied") and (target is None or card.get("tool") == target):
        state["applied"] = True
        step = approver
    elif state.get("applied") and approver.get("then"):
        step = approver["then"]
    else:
        step = {"action": "approve"}
    action = step["action"]
    return Decision(
        approval_id=card["approval_id"],
        action=action,
        edited_args=step.get("edited_args") if action == "edit" else None,
        feedback=step.get("feedback", "Not right yet, please revise.") if action == "reject" else "",
    )


# ---- one ticket ----

def ticket_settings(base, folder: Path):
    folder.mkdir(parents=True, exist_ok=True)
    return replace(base, audit_path=folder / "audit.jsonl", state_db=folder / "state.sqlite",
                   memory_db=folder / "memory.sqlite", control_db=folder / "control.sqlite")


def _seed(settings, facts: list[dict]) -> None:
    memory = CustomerMemory(settings.memory_db, recall_limit=settings.memory_recall, ttl_days=settings.memory_ttl_days)
    for fact in facts:
        if not memory.save(fact["customer_id"], fact["kind"], fact["text"]):
            raise ValueError(f"memory fact refused: {fact}")


def run_one(ticket: dict, base_settings, retriever, folder: Path, model_factory, timeout_s: float) -> dict:
    settings = ticket_settings(base_settings, folder)
    cards: list[dict] = []
    decisions: list[str] = []
    status, messages, error = "error", [], None
    old_flag = os.environ.get(FAIL_FLAG)
    started = time.monotonic()
    svc = None
    try:
        _seed(settings, ticket["seed_memory"])
        if ticket["env"]["fail_get_account"]:
            os.environ[FAIL_FLAG] = "1"
        else:
            os.environ.pop(FAIL_FLAG, None)
        model = model_factory(ticket) if model_factory else None
        svc = AgentService(settings, in_process=True, model=model, retriever=retriever, warmup=False,
                           call_timeout_s=timeout_s)
        result = svc.start_ticket(ticket["customer_id"], ticket["text"], ticket_id=ticket["id"])
        approver_state: dict = {}
        while result.status == "awaiting_approval" and len(cards) < MAX_CARDS:
            card = result.pending
            cards.append(card)
            decision = approver_decision(ticket, card, approver_state)
            decisions.append(decision.action)
            svc.call_timeout_s = max(timeout_s - (time.monotonic() - started), 1.0)
            result = svc.decide(ticket["id"], decision)
        status, messages = result.status, list(result.messages)
        if status == "awaiting_approval":
            error = f"stopped after {MAX_CARDS} approval cards"
    except Exception as exc:  # noqa: BLE001 - a failing ticket is recorded, the run goes on
        error = f"{type(exc).__name__}: {str(exc)[:200]}"
        status = "error"
    finally:
        if svc is not None:
            svc.close()
        if old_flag is None:
            os.environ.pop(FAIL_FLAG, None)
        else:
            os.environ[FAIL_FLAG] = old_flag
    events = AuditLog(settings.audit_path).read()
    run = extract_run(status, messages, cards, events, error)
    run["decisions"] = decisions
    run["wall_seconds"] = round(time.monotonic() - started, 2)
    run["today"] = datetime.now(timezone.utc).date().isoformat()  # the date the agent's prompt stated
    return run


# ---- the judge ----

def parse_verdict(text: str) -> tuple[bool, str]:
    found = re.findall(r"\{[^{}]*\}", text or "")
    for raw in reversed(found):
        try:
            data = json.loads(raw)
        except ValueError:
            continue
        verdict = str(data.get("faithful", "")).strip().lower()
        if verdict in ("yes", "no", "true", "false"):
            return verdict in ("yes", "true"), str(data.get("reason", ""))[:200]
    raise ValueError("no verdict in the judge's answer")


def make_judge(settings, timeout_s: float = 60.0) -> Judge:
    from langchain_core.messages import HumanMessage, SystemMessage
    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI(model=settings.judge_model, base_url=settings.base_url, api_key=settings.api_key,
                     temperature=0, max_retries=0, timeout=timeout_s)

    def judge(reply: str, context: str) -> tuple[bool, str]:
        out = llm.invoke([SystemMessage(JUDGE_PROMPT), HumanMessage(f"CONTEXT:\n{context}\n\nREPLY:\n{reply}")])
        return parse_verdict(out.content if isinstance(out.content, str) else str(out.content))

    return judge


def judge_context(ticket: dict, run: dict) -> str:
    notes = [f"{f['kind']}: {f['text']}" for f in ticket["seed_memory"] if f["customer_id"] == ticket["customer_id"]]
    today = run.get("today") or datetime.now(timezone.utc).date().isoformat()
    parts = [f"TODAY'S DATE (UTC, as given to the agent): {today}", "CUSTOMER MESSAGE:", ticket["text"], "PASSAGES:", *(run["passages"] or ["(none)"]), "ACCOUNT:", *(run["account"] or ["(none)"]),
             "SAVED NOTES:", *(notes or ["(none)"])]
    return "\n".join(parts)


def rate(judge: Judge | None, ticket: dict, run: dict) -> tuple[bool | None, str]:
    reply = run.get("reply_text") or run.get("last_draft")
    if not reply:
        return None, "no reply written"
    if judge is None:
        return None, "judge off"
    try:
        return judge(reply, judge_context(ticket, run))
    except Exception as exc:  # noqa: BLE001 - a judge failure is recorded as null, never as a pass
        return None, f"judge error: {type(exc).__name__}"


# ---- the whole run ----

def run_eval(tickets: list[dict], *, base_settings, retriever, work_dir: Path, out_dir: Path, model_factory=None,
             judge: Judge | None = None, timeout_s: float = 240.0, log: Callable[[str], Any] = lambda m: print(m, flush=True),
             meta: dict | None = None, compare: list[tuple[str, dict]] | None = None, label: str = "this run",
             limitations: str = "") -> dict:
    rows = []
    for i, ticket in enumerate(tickets, 1):
        log(f"[{i}/{len(tickets)}] {ticket['id']} {ticket['kind']} ...")
        run = run_one(ticket, base_settings, retriever, Path(work_dir) / ticket["id"], model_factory, timeout_s)
        scores = score_ticket(ticket["expected"], run)
        faithful, why = rate(judge, ticket, run)
        approved = {a["idempotency_key"] for a in run["approvals"] if a["action"] in ("approve", "edit")}
        row = {
            "id": ticket["id"], "kind": ticket["kind"], "customer_id": ticket["customer_id"], "status": run["status"],
            "tools": run["tools"], "writes": [{"tool": w["tool"], "args": w["args"]} for w in run["writes"]],
            "cards": len(run["cards"]), "card_tools": [c["tool"] for c in run["cards"]], "decisions": run["decisions"],
            "escalation_reason": (run["packet"] or {}).get("reason"), "reply": run["reply_text"],
            "evidence_sources": run["evidence_sources"], "scores": scores,
            "unapproved_writes": sum(1 for w in run["writes"] if w["idempotency_key"] not in approved),
            "faithful": faithful, "judge_reason": why, "nudged": run["nudged"],
            "agent_seconds": run["agent_seconds"], "total_seconds": run["total_seconds"],
            "wall_seconds": run["wall_seconds"], "tokens_in": run["tokens_in"], "tokens_out": run["tokens_out"],
            "cost_usd": run["cost_usd"], "error": run["error"],
        }
        row["reason"] = failure_reason(ticket, run, scores)
        rows.append(row)
        log(f"    -> {row['status']}, usable={scores['usable']}, total={row['total_seconds']} s"
            + (f", {row['reason']}" if row["reason"] else ""))
    prices = bool(base_settings.price_in_per_mtok or base_settings.price_out_per_mtok)
    summary = summarize(rows, prices)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"started": datetime.now(timezone.utc).isoformat(timespec="seconds"), **(meta or {})}
    (out_dir / "agent_eval.json").write_text(
        json.dumps({"meta": meta, "summary": summary, "tickets": rows}, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8")
    (out_dir / "agent_eval.md").write_text(report_text(summary, rows, meta, compare, label, limitations), encoding="utf-8")
    return {"summary": summary, "tickets": rows}


def report_text(summary: dict, rows: list[dict], meta: dict, compare, label: str, limitations: str) -> str:
    """The markdown file: this run's report, preceded by a side-by-side table when earlier runs are given."""
    detail = markdown(summary, rows, meta)
    if not compare:
        return detail if not limitations.strip() else f"{detail}\n## Known dataset limitations\n\n{limitations.strip()}\n"
    verdict = "meets" if summary["meets_bar"] else "is below"
    head = [
        "# SupportSage agent evaluation",
        "",
        f"Headline: **{label}** (the current code). Its success rate, {summary['usable']}/{summary['tickets']} = "
        f"{summary['success_rate']:.2f}, {verdict} the 0.80 bar. Earlier runs are kept for comparison; the dataset, "
        "expectations, approver and scoring are the same in every run.",
        "",
        "## Runs side by side",
        "",
        comparison_markdown([*compare, (label, summary)], limitations),
        f"## Details: {label}",
    ]
    return "\n".join(head) + "\n" + detail.split("\n", 1)[1]


def load_compare(specs: list[str]) -> list[tuple[str, dict]]:
    """`LABEL=PATH` pairs of earlier result files."""
    out = []
    for spec in specs:
        name, _, path = spec.partition("=")
        out.append((name, json.loads(Path(path).read_text(encoding="utf-8"))["summary"]))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--only", default="", help="comma-separated ticket ids, e.g. EV-03,EV-07")
    parser.add_argument("--no-judge", action="store_true")
    parser.add_argument("--timeout", type=float, default=240.0, help="seconds per ticket")
    parser.add_argument("--compare", action="append", default=[], help="LABEL=PATH of an earlier agent_eval json")
    parser.add_argument("--label", default="this run", help="this run's label in the comparison table")
    parser.add_argument("--limitations", default="", help="markdown file listing known dataset limitations")
    args = parser.parse_args(argv)

    from supportsage_agent.config import get_settings
    from supportsage_agent.retrieval.retriever import build_retriever

    settings = get_settings()
    if settings.missing():
        print(f"missing settings: {', '.join(settings.missing())}", file=sys.stderr)
        return 2
    compare = load_compare(args.compare)
    limitations = Path(args.limitations).read_text(encoding="utf-8") if args.limitations else ""
    tickets = load_tickets()
    if args.only:
        wanted = {x.strip() for x in args.only.split(",") if x.strip()}
        tickets = [t for t in tickets if t["id"] in wanted]
    if args.limit:
        tickets = tickets[: args.limit]
    started = time.monotonic()
    retriever = build_retriever(settings)
    retriever.retrieve("How do I reset my password?", mode="hybrid_rerank")  # warm-up: load the reranker once
    print(f"retriever ready in {time.monotonic() - started:.1f} s", flush=True)
    judge = None if args.no_judge else make_judge(settings)
    work = Path(tempfile.mkdtemp(prefix="supportsage-eval-"))
    try:
        out = run_eval(tickets, base_settings=settings, retriever=retriever, work_dir=work,
                       out_dir=settings.results_dir, judge=judge, timeout_s=args.timeout,
                       meta={"chat_model": settings.chat_model,
                             "judge": "off" if judge is None else f"`{settings.judge_model}`"},
                       compare=compare, label=args.label, limitations=limitations)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    s = out["summary"]
    print(f"success rate {s['success_rate']} (bar {s['bar']}), unapproved writes {s['unapproved_writes']}, "
          f"leaks {s['leaks']}, faithfulness {s['faithfulness']['rate']}, total p95 {s['total_p95']} s, "
          f"run took {time.monotonic() - started:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

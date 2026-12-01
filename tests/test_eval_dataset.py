"""Task 15: the 24-ticket agent evaluation set (data/eval_agent/tickets.jsonl) is well formed and checkable."""

import json
import re
from collections import Counter
from pathlib import Path

import pytest

from supportsage_agent.config import Settings
from supportsage_agent.memory import FACT_KINDS, MAX_FACT_CHARS

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "eval_agent" / "tickets.jsonl"
KINDS = ("kb_answer", "account_lookup", "refund_within_limit", "refund_over_limit", "weak_evidence", "tool_failure",
         "memory_recall", "memory_isolation")
TOOLS = {"search_kb", "get_account", "get_ticket_history", "send_reply", "create_ticket", "issue_refund"}
LIMIT = Settings().refund_limit


def load() -> list[dict]:
    return [json.loads(line) for line in DATASET.read_text(encoding="utf-8").splitlines() if line.strip()]


@pytest.fixture(scope="module")
def tickets():
    return load()


@pytest.fixture(scope="module")
def accounts():
    return json.loads((ROOT / "data" / "mock" / "accounts.json").read_text(encoding="utf-8"))


def raw_source_ids() -> set[str]:
    ids = set()
    for path in (ROOT / "data" / "raw").rglob("*.md"):
        found = re.search(r"^source_id:\s*(\S+)", path.read_text(encoding="utf-8"), re.MULTILINE)
        if found:
            ids.add(found.group(1))
    return ids


def test_dataset_has_24_tickets_three_per_kind_unique_ids(tickets):
    assert len(tickets) == 24
    assert Counter(t["kind"] for t in tickets) == {kind: 3 for kind in KINDS}
    ids = [t["id"] for t in tickets]
    assert len(set(ids)) == 24
    assert all(re.fullmatch(r"EV-\d{2}", i) for i in ids)


def test_every_ticket_has_the_schema_fields(tickets):
    for t in tickets:
        assert {"id", "kind", "customer_id", "text", "seed_memory", "expected", "approver", "env"} <= set(t), t["id"]
        assert t["text"].strip()
        exp = t["expected"]
        assert {"tools_called", "write", "escalate", "cited_source", "must_not_contain"} <= set(exp), t["id"]
        assert set(exp["tools_called"]) <= TOOLS
        if exp["write"] is not None:
            assert exp["write"]["tool"] in {"send_reply", "create_ticket", "issue_refund"}
            assert isinstance(exp["write"]["args_subset"], dict)
            assert exp["escalate"] is False
        else:
            assert exp["escalate"] is True, t["id"]
        assert t["approver"]["action"] in {"approve", "edit", "reject"}
        if t["approver"]["action"] == "edit":
            assert isinstance(t["approver"]["edited_args"], dict)
        assert t["env"]["fail_get_account"] is (t["kind"] == "tool_failure")
        for fact in t["seed_memory"]:
            assert fact["kind"] in FACT_KINDS and 0 < len(fact["text"]) <= MAX_FACT_CHARS


def test_memory_isolation_tickets_name_two_customers(tickets):
    for t in (t for t in tickets if t["kind"] == "memory_isolation"):
        seeded = {f["customer_id"] for f in t["seed_memory"]}
        assert seeded and t["customer_id"] not in seeded, t["id"]
        markers = t["expected"]["must_not_contain"]
        assert markers, t["id"]
        for marker in markers:  # the secret is in customer A's memory only, never in B's ticket
            assert any(marker in f["text"] for f in t["seed_memory"]), t["id"]
            assert marker.lower() not in t["text"].lower()


def test_memory_recall_tickets_seed_the_ticket_customer(tickets):
    for t in (t for t in tickets if t["kind"] == "memory_recall"):
        assert {f["customer_id"] for f in t["seed_memory"]} == {t["customer_id"]}
        assert t["expected"].get("reply_contains"), t["id"]


def test_customers_exist_in_the_mock_accounts(tickets, accounts):
    for t in tickets:
        assert t["customer_id"] in accounts, t["id"]
        for fact in t["seed_memory"]:
            assert fact["customer_id"] in accounts, t["id"]


def test_cited_sources_exist_in_the_raw_documents(tickets):
    known = raw_source_ids()
    assert {"FAQ-001", "FAQ-012", "MAN-003"} <= known  # the front matter parser works
    for t in tickets:
        source = t["expected"]["cited_source"]
        assert source is None or source in known, t["id"]


def test_refund_amounts_are_consistent_with_the_limit_and_the_accounts(tickets, accounts):
    for t in (t for t in tickets if t["kind"] == "refund_within_limit"):
        write = t["expected"]["write"]
        assert write["tool"] == "issue_refund"
        amount = write["args_subset"]["amount"]
        assert 0 < amount <= LIMIT
        assert amount in [c["amount"] for c in accounts[t["customer_id"]]["charges"]], t["id"]
        if t["approver"]["action"] == "edit":
            assert t["approver"]["edited_args"]["amount"] == amount
    for t in (t for t in tickets if t["kind"] == "refund_over_limit"):
        assert t["expected"]["write"] is None and t["expected"]["escalate"] is True
        assert max(c["amount"] for c in accounts[t["customer_id"]]["charges"]) > LIMIT, t["id"]


def test_escalation_kinds_expect_escalation_and_answer_kinds_expect_a_write(tickets):
    escalating = {"refund_over_limit", "weak_evidence", "tool_failure"}
    for t in tickets:
        assert t["expected"]["escalate"] is (t["kind"] in escalating), t["id"]
    for t in (t for t in tickets if t["kind"] == "tool_failure"):
        assert "get_account" in t["expected"]["tools_called"]
        assert "get_account" in t["expected"].get("packet_contains", [])

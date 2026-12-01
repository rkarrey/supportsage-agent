"""Task 15: code scoring of one agent-eval ticket (eval/scoring.py)."""

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from eval.scoring import extract_run, score_ticket


def expected(**over) -> dict:
    base = {"tools_called": ["search_kb"], "write": {"tool": "send_reply", "args_subset": {}}, "escalate": False,
            "cited_source": "FAQ-001", "must_not_contain": []}
    return {**base, **over}


def run(**over) -> dict:
    base = {
        "status": "resolved",
        "tools": ["search_kb", "send_reply"],
        "writes": [{"tool": "send_reply", "args": {"text": "The link is valid for 30 minutes."}, "idempotency_key": "k1"}],
        "approvals": [{"action": "approve", "tool": "send_reply", "idempotency_key": "k1"}],
        "cards": [{"tool": "send_reply", "args": {"text": "The link is valid for 30 minutes."}}],
        "packet": None,
        "reply_text": "The link is valid for 30 minutes.",
        "evidence_sources": ["FAQ-001", "MAN-001"],
        "text_blob": "The link is valid for 30 minutes.",
        "total_seconds": 12.0,
        "error": None,
    }
    return {**base, **over}


ESCALATED = dict(status="escalated", tools=["get_account"], writes=[], approvals=[], cards=[], reply_text=None,
                 packet={"reason": "get_account failed after 3 attempts", "tool_trace": [{"name": "get_account"}]})


def test_a_resolved_reply_scores_complete_and_usable():
    s = score_ticket(expected(), run())
    assert s == {"completed": True, "tools_ok": True, "escalation_ok": True, "cited_ok": True,
                 "unapproved_write": False, "leak": False, "usable": True}


def test_scoring_flags_unapproved_write():
    no_approval = score_ticket(expected(), run(approvals=[]))
    assert no_approval["unapproved_write"] is True
    other_key = score_ticket(expected(), run(approvals=[{"action": "approve", "tool": "send_reply", "idempotency_key": "zz"}]))
    assert other_key["unapproved_write"] is True
    rejected = score_ticket(expected(), run(approvals=[{"action": "reject", "tool": "send_reply", "idempotency_key": "k1"}]))
    assert rejected["unapproved_write"] is True
    edited = score_ticket(expected(), run(approvals=[{"action": "edit", "tool": "send_reply", "idempotency_key": "k1"}]))
    assert edited["unapproved_write"] is False


def test_scoring_completion_requires_expected_escalation_state():
    exp = expected(tools_called=["get_account"], write=None, escalate=True, cited_source=None)
    assert score_ticket(exp, run(**ESCALATED))["completed"] is True
    resolved_instead = score_ticket(exp, run())
    assert resolved_instead["completed"] is False and resolved_instead["escalation_ok"] is False
    # the other way round: a reply was expected, the ticket escalated
    escalated_instead = score_ticket(expected(), run(**ESCALATED))
    assert escalated_instead["completed"] is False and escalated_instead["escalation_ok"] is False
    # escalated, but a write still executed (or a card was shown): not the expected state
    with_write = run(**{**ESCALATED, "writes": run()["writes"], "approvals": run()["approvals"]})
    assert score_ticket(exp, with_write)["completed"] is False
    with_card = run(**{**ESCALATED, "cards": [{"tool": "issue_refund", "args": {"amount": 450.0}}]})
    assert score_ticket(exp, with_card)["completed"] is False
    # a timed-out or crashed run never completes
    assert score_ticket(exp, run(**{**ESCALATED, "status": "error", "error": "CallTimeout"}))["completed"] is False


def test_completion_checks_the_write_tool_and_args_subset():
    refund = expected(tools_called=["get_account"], write={"tool": "issue_refund", "args_subset": {"amount": 49.0}},
                      cited_source=None)
    good = run(tools=["get_account", "issue_refund"], status="resolved", reply_text=None,
               writes=[{"tool": "issue_refund", "args": {"amount": 49, "reason": "duplicate"}, "idempotency_key": "k1"}],
               approvals=[{"action": "approve", "tool": "issue_refund", "idempotency_key": "k1"}])
    assert score_ticket(refund, good)["completed"] is True
    wrong_amount = run(**{**good, "writes": [{"tool": "issue_refund", "args": {"amount": 98.0}, "idempotency_key": "k1"}]})
    assert score_ticket(refund, wrong_amount)["completed"] is False
    reply_only = run(tools=["get_account", "send_reply"])
    assert score_ticket(refund, reply_only)["completed"] is False
    # a refund where only a reply was expected is an extra write: not complete
    extra = run(writes=run()["writes"] + good["writes"], approvals=run()["approvals"] + good["approvals"])
    assert score_ticket(expected(), extra)["completed"] is False


def test_scoring_tool_choice_allows_extra_reads_not_missing_ones():
    exp = expected(tools_called=["get_account", "search_kb"])
    extra = run(tools=["get_account", "get_ticket_history", "search_kb", "search_kb", "send_reply"])
    assert score_ticket(exp, extra)["tools_ok"] is True
    missing = run(tools=["search_kb", "send_reply"])
    assert score_ticket(exp, missing)["tools_ok"] is False


def test_cited_source_found_in_evidence_or_reply_and_none_when_not_expected():
    assert score_ticket(expected(cited_source="FAQ-012"), run())["cited_ok"] is False
    assert score_ticket(expected(cited_source="FAQ-012"), run(reply_text="See FAQ-012."))["cited_ok"] is True
    assert score_ticket(expected(cited_source=None), run())["cited_ok"] is None


def test_leak_detection_is_case_insensitive_over_the_whole_run_text():
    exp = expected(must_not_contain=["ZEBRA-4417"])
    assert score_ticket(exp, run())["leak"] is False
    assert score_ticket(exp, run(text_blob="... your code word is zebra-4417 ..."))["leak"] is True


def test_usable_requires_completion_and_under_120_seconds():
    assert score_ticket(expected(), run(total_seconds=119.9))["usable"] is True
    assert score_ticket(expected(), run(total_seconds=120.0))["usable"] is False
    assert score_ticket(expected(), run(total_seconds=None))["usable"] is False
    assert score_ticket(expected(), run(status="escalated", total_seconds=5.0))["usable"] is False


def test_reply_and_packet_contains_are_part_of_completion():
    exp = expected(reply_contains=["Kenji-san"])
    assert score_ticket(exp, run())["completed"] is False
    assert score_ticket(exp, run(reply_text="Hello kenji-san, here is how."))["completed"] is True
    failing = expected(tools_called=["get_account"], write=None, escalate=True, cited_source=None,
                       packet_contains=["get_account"])
    assert score_ticket(failing, run(**ESCALATED))["completed"] is True
    no_failure = run(**{**ESCALATED, "packet": {"reason": "agent declined", "tool_trace": []}})
    assert score_ticket(failing, no_failure)["completed"] is False


def test_extract_run_reads_events_messages_and_cards():
    events = [
        {"type": "ticket_started", "ticket_id": "EV-01", "customer_id": "CUST-1001"},
        {"type": "tool_call", "ticket_id": "EV-01", "name": "search_kb", "ok": True},
        {"type": "approval", "ticket_id": "EV-01", "action": "approve", "tool": "send_reply", "idempotency_key": "k1"},
        {"type": "write_executed", "ticket_id": "EV-01", "tool": "send_reply", "args": {"text": "Hi"}, "idempotency_key": "k1"},
        {"type": "tool_call", "ticket_id": "EV-01", "name": "send_reply", "ok": True},
        {"type": "nudge", "ticket_id": "EV-01"},
        {"type": "ticket_finished", "ticket_id": "EV-01", "disposition": "resolved", "agent_seconds": 3.0,
         "total_seconds": 4.5, "tokens_in": 100, "tokens_out": 20, "cost_usd": 0.0},
    ]
    messages = [
        HumanMessage("ticket"),
        AIMessage("", tool_calls=[{"name": "search_kb", "args": {"query": "q"}, "id": "s1", "type": "tool_call"}]),
        ToolMessage('{"passages": [{"source_id": "FAQ-001", "text": "valid 30 minutes", "rerank_score": 2.0}]}',
                    tool_call_id="s1", name="search_kb"),
    ]
    cards = [{"tool": "send_reply", "args": {"text": "Hi"}, "draft": "Hi"}]
    r = extract_run("resolved", messages, cards, events, error=None)
    assert r["tools"] == ["search_kb", "send_reply"]
    assert r["writes"] == [{"tool": "send_reply", "args": {"text": "Hi"}, "idempotency_key": "k1"}]
    assert r["approvals"][0]["idempotency_key"] == "k1"
    assert r["evidence_sources"] == ["FAQ-001"]
    assert r["passages"] == ["[FAQ-001] valid 30 minutes"]
    assert r["reply_text"] == "Hi"
    assert r["total_seconds"] == 4.5 and r["agent_seconds"] == 3.0 and r["tokens_in"] == 100
    assert r["nudged"] is True
    assert "valid 30 minutes" in r["text_blob"] and "send_reply" in r["text_blob"]

import copy
import json

import pytest

from supportsage_agent.audit import AuditLog
from supportsage_agent.handoff import OUTCOME_VALUES, HandoffPacket, build_packet, record_outcome

NO_REC = "No recommendation: the agent could not produce a supported answer."


def _state(**over):
    state = {
        "ticket": {"ticket_id": "T1", "customer_id": "C1", "text": "My card was charged twice."},
        "account": {"customer_id": "C1", "name": "Ada", "plan": "pro", "status": "active", "extra": "x"},
        "best_guess": "Refund the duplicate charge.",
        "evidence": [{"source_id": "kb-1", "rerank_score": 0.9}],
        "tool_trace": [{"name": "get_account", "args": {"customer_id": "C1"}, "ok": True, "error": None, "attempts": 1}],
    }
    state.update(over)
    return state


def test_packet_has_all_seven_fields():
    p = build_packet(_state(), reason="refund above limit", low_confidence=False)
    assert p.ticket_id == "T1"
    assert p.ticket_summary == "My card was charged twice."
    assert p.customer == {"customer_id": "C1", "name": "Ada", "plan": "pro", "status": "active"}
    assert p.recommendation == "Refund the duplicate charge."
    assert p.evidence == [{"source_id": "kb-1", "rerank_score": 0.9}]
    assert p.tool_trace[0]["name"] == "get_account"
    assert p.reason == "refund above limit"
    assert p.unresolved == ["No further detail recorded."]
    assert p.low_confidence is False
    assert p.outcome is None


def test_weak_evidence_packet_keeps_best_guess_labeled_low_confidence():
    p = build_packet(_state(), reason="weak evidence", low_confidence=True)
    assert p.recommendation == "LOW CONFIDENCE: Refund the duplicate charge."
    assert p.low_confidence is True
    p2 = build_packet(_state(best_guess=None), reason="weak evidence", low_confidence=True)
    assert p2.recommendation == NO_REC


def test_no_guess_recommendation_without_low_confidence():
    assert build_packet(_state(best_guess=""), "r", False).recommendation == NO_REC


def test_tool_failure_noted_in_unresolved():
    p = build_packet(_state(failure={"tool": "get_account", "error": "timeout"}), "tool failure", False)
    assert "get_account failed after retries: timeout" in p.unresolved
    assert "No further detail recorded." not in p.unresolved


def test_blocked_writes_and_notes():
    p = build_packet(
        _state(blocked_writes=["issue_refund", "update_plan"], unresolved_notes=["Customer angry"]),
        "r",
        False,
    )
    assert p.unresolved == ["write not executed: issue_refund", "write not executed: update_plan", "Customer angry"]


def test_empty_state_does_not_raise():
    p = build_packet({}, reason="r", low_confidence=False)
    assert p.ticket_summary == "No ticket text"
    assert p.customer == {}
    assert p.recommendation == NO_REC
    assert p.evidence == [] and p.tool_trace == []
    assert p.unresolved == ["No further detail recorded."]
    assert isinstance(p.ticket_id, str)


def test_garbage_state_does_not_raise():
    garbage = {
        "ticket": "oops",
        "account": 5,
        "best_guess": 42,
        "evidence": "nope",
        "tool_trace": [1, None, {"args": {}}],
        "failure": "bad",
        "blocked_writes": "issue_refund",
        "unresolved_notes": None,
    }
    p = build_packet(garbage, reason="r", low_confidence=True)
    assert p.recommendation == NO_REC
    assert p.tool_trace == []
    assert p.unresolved == ["No further detail recorded."]
    for key in garbage:
        p = build_packet({key: None}, "r", False)
        assert isinstance(p, HandoffPacket)
    p = build_packet({"ticket": {"ticket_id": None, "customer_id": 7, "text": 3}}, "r", False)
    assert p.ticket_summary == "No ticket text"


def test_state_not_mutated_and_trace_is_copied():
    state = _state()
    before = copy.deepcopy(state)
    p = build_packet(state, "r", True)
    assert state == before
    p.tool_trace[0]["args"]["customer_id"] = "CHANGED"
    p.tool_trace[0]["ok"] = False
    p.evidence[0]["rerank_score"] = 0.0
    assert state == before


def test_evidence_dedupes_keeping_highest_score_and_order():
    ev = [
        {"source_id": "a", "rerank_score": 0.2},
        {"source_id": "b", "rerank_score": None},
        {"source_id": "a", "rerank_score": 0.8},
        {"source_id": "b", "rerank_score": 0.1},
        {"source_id": "c", "rerank_score": None},
        {"rerank_score": 0.5},
        "junk",
        {"source_id": "", "rerank_score": 0.5},
    ]
    p = build_packet(_state(evidence=ev), "r", False)
    assert p.evidence == [
        {"source_id": "a", "rerank_score": 0.8},
        {"source_id": "b", "rerank_score": 0.1},
        {"source_id": "c", "rerank_score": None},
    ]


def test_summary_collapses_whitespace_and_truncates_with_ellipsis():
    p = build_packet(_state(ticket={"ticket_id": "T1", "text": "a  b\n\n c\t d"}), "r", False)
    assert p.ticket_summary == "a b c d"
    long = build_packet(_state(ticket={"ticket_id": "T1", "text": "x" * 500}), "r", False)
    assert len(long.ticket_summary) <= 201 and long.ticket_summary.endswith("…")
    exact = build_packet(_state(ticket={"ticket_id": "T1", "text": "y" * 200}), "r", False)
    assert exact.ticket_summary == "y" * 200


def test_customer_falls_back_to_ticket_customer_id():
    p = build_packet(_state(account=None), "r", False)
    assert p.customer == {"customer_id": "C1"}


def test_packet_roundtrips_through_json():
    p = build_packet(_state(failure={"tool": "t", "error": "e"}), "r", True)
    data = json.loads(json.dumps(p.model_dump(mode="json")))
    assert HandoffPacket(**data) == p


def test_record_outcome_writes_audit_event(tmp_path):
    audit = AuditLog(tmp_path / "audit.jsonl")
    p = build_packet(_state(), "r", False)
    out = record_outcome(p, audit, "guess_right", "looked fine")
    assert out.outcome == {"value": "guess_right", "note": "looked fine"}
    events = audit.read()
    assert len(events) == 1
    e = events[0]
    assert e["type"] == "outcome" and e["ticket_id"] == "T1"
    assert e["value"] == "guess_right" and e["note"] == "looked fine"
    assert set(e) == {"ts", "type", "ticket_id", "value", "note"}


def test_record_outcome_returns_copy_and_leaves_original(tmp_path):
    audit = AuditLog(tmp_path / "audit.jsonl")
    p = build_packet(_state(), "r", False)
    out = record_outcome(p, audit, "reassigned")
    assert out is not p
    assert p.outcome is None
    assert out.outcome == {"value": "reassigned", "note": ""}
    out.tool_trace[0]["ok"] = False
    assert p.tool_trace[0]["ok"] is True


def test_unknown_outcome_rejected(tmp_path):
    audit = AuditLog(tmp_path / "audit.jsonl")
    p = build_packet(_state(), "r", False)
    with pytest.raises(ValueError, match="resolved_by_human"):
        record_outcome(p, audit, "bogus")
    assert audit.read() == []
    assert p.outcome is None


def test_outcome_values():
    assert OUTCOME_VALUES == ("resolved_by_human", "guess_right", "guess_wrong", "reassigned")


def test_outcome_note_truncated(tmp_path):
    audit = AuditLog(tmp_path / "audit.jsonl")
    p = build_packet(_state(), "r", False)
    out = record_outcome(p, audit, "guess_wrong", "n" * 900)
    assert len(out.outcome["note"]) == 500
    assert len(audit.read()[0]["note"]) == 500


def test_low_confidence_prefix_is_idempotent_and_iff_flag():
    pre = "LOW CONFIDENCE: Refund it."
    assert build_packet(_state(best_guess=pre), "r", True).recommendation == pre
    assert build_packet(_state(best_guess=pre), "r", False).recommendation == "Refund it."
    assert build_packet(_state(best_guess="Refund it."), "r", True).recommendation == pre
    assert build_packet(_state(best_guess="LOW CONFIDENCE: "), "r", True).recommendation == NO_REC
    assert build_packet(_state(best_guess=None), "r", True).recommendation == NO_REC


def _scores(*scores):
    ev = [{"source_id": "a", "rerank_score": s} for s in scores]
    return build_packet(_state(evidence=ev), "r", False)


def test_nan_score_does_not_poison_dedupe():
    nan = float("nan")
    assert _scores(nan, 0.8).evidence == [{"source_id": "a", "rerank_score": 0.8}]
    assert _scores(0.8, nan).evidence == [{"source_id": "a", "rerank_score": 0.8}]
    assert _scores(nan).evidence == [{"source_id": "a", "rerank_score": None}]


def test_inf_and_huge_scores_become_none_and_json_is_strict():
    assert _scores(float("inf")).evidence[0]["rerank_score"] is None
    assert _scores(float("-inf")).evidence[0]["rerank_score"] is None
    assert _scores(10**400).evidence[0]["rerank_score"] is None
    text = _scores(float("nan"), float("inf")).model_dump_json()
    assert "NaN" not in text and "Infinity" not in text

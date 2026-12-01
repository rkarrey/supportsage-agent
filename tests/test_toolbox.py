import copy
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from supportsage_agent.audit import AuditLog
from supportsage_agent.config import Settings
from supportsage_agent.toolbox import ToolBox


class FakeRetriever:
    def __init__(self, scores=(0.5, 2.0), raises=False):
        self.calls = []
        self.scores = scores
        self.raises = raises

    def retrieve(self, query, mode="hybrid_rerank"):
        self.calls.append((query, mode))
        if self.raises:
            raise RuntimeError("index down")
        return SimpleNamespace(
            chunks=[SimpleNamespace(source_id=f"s{i}", text=f"t{i}", rerank_score=s) for i, s in enumerate(self.scores)]
        )


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.delenv("SUPPORTSAGE_FAIL_GET_ACCOUNT", raising=False)
    now = [0.0]
    audit = AuditLog(tmp_path / "audit.jsonl")
    audit.append("ticket_started", "TCK-9001", customer_id="CUST-1001")
    settings = Settings()
    retr = FakeRetriever()
    tb = ToolBox(settings, retr, audit, clock=lambda: now[0])
    return SimpleNamespace(tb=tb, retr=retr, audit=audit, now=now, settings=settings)


def writes(audit):
    return [e for e in audit.read() if e["type"] == "write_executed"]


def test_search_kb_caches_24h_and_second_call_skips_retriever(env):
    r1 = env.tb.search_kb("Reset  Password")
    assert r1.ok and r1.data["best_rerank"] == 2.0
    assert r1.data["passages"][0] == {"source_id": "s0", "text": "t0", "rerank_score": 0.5}
    r2 = env.tb.search_kb("reset password")
    assert r2.data == r1.data and len(env.retr.calls) == 1
    env.now[0] = env.settings.kb_cache_ttl_s + 1
    env.tb.search_kb("reset password")
    assert len(env.retr.calls) == 2


def test_search_kb_no_scores_and_retriever_error(env):
    env.retr.scores = (None,)
    assert env.tb.search_kb("a").data["best_rerank"] is None
    bad = ToolBox(env.settings, FakeRetriever(raises=True), env.audit)
    res = bad.search_kb("x")
    assert not res.ok and res.retryable and res.error


def test_blank_query_returns_not_ok_not_retryable(env):
    r = env.tb.search_kb("   ")
    assert (r.ok, r.error, r.retryable) == (False, "blank_query", False)


def test_account_read_cache_60s(env, monkeypatch):
    a = env.tb.get_account("CUST-1001")
    assert a.ok and a.data["customer_id"] == "CUST-1001"
    import supportsage_agent.toolbox as tbm

    calls = []
    orig = tbm.load_accounts
    monkeypatch.setattr(tbm, "load_accounts", lambda s: calls.append(1) or orig(s))
    env.now[0] = 30
    env.tb.get_account("CUST-1001")
    assert not calls
    env.now[0] = 61
    env.tb.get_account("CUST-1001")
    assert calls
    h = env.tb.get_ticket_history("CUST-1001")
    assert h.ok and isinstance(h.data, list)


def test_unknown_customer_not_found_not_retryable(env):
    for fn in (env.tb.get_account, env.tb.get_ticket_history):
        r = fn("CUST-0000")
        assert (r.ok, r.error, r.retryable) == (False, "not_found", False)
    assert env.tb.get_account("  ").error == "not_found"


def test_failure_flag_makes_get_account_fail_retryable(env, monkeypatch):
    assert env.tb.get_account("CUST-1001").ok  # cached
    monkeypatch.setenv("SUPPORTSAGE_FAIL_GET_ACCOUNT", "1")
    r = env.tb.get_account("CUST-1001")
    assert (r.ok, r.error, r.retryable) == (False, "simulated_failure", True)
    monkeypatch.delenv("SUPPORTSAGE_FAIL_GET_ACCOUNT")
    assert env.tb.get_account("CUST-1001").ok


def test_writes_are_never_cached(env):
    env.tb.send_reply("TCK-9001", "hi", "k1")
    env.tb.send_reply("TCK-9001", "hi again", "k2")
    assert len(writes(env.audit)) == 2


def test_send_reply_logs_write_executed(env):
    r = env.tb.send_reply("TCK-9001", "hello", "k1")
    assert r.ok
    (e,) = writes(env.audit)
    assert e["ticket_id"] == "TCK-9001" and e["tool"] == "send_reply"
    assert e["args"] == {"ticket_id": "TCK-9001", "text": "hello"}
    assert e["idempotency_key"] == "k1"


def test_same_idempotency_key_executes_once(env):
    env.tb.send_reply("TCK-9001", "hello", "k1")
    again = ToolBox(env.settings, env.retr, env.audit).send_reply("TCK-9001", "hello", "k1")
    assert again.ok and again.data["duplicate"] is True
    assert len(writes(env.audit)) == 1


def test_unknown_ticket_for_send_reply_not_found(env):
    r = env.tb.send_reply("TCK-0", "hi", "k")
    assert (r.ok, r.error, r.retryable) == (False, "not_found", False)
    assert env.tb.send_reply("", "hi", "k").error == "not_found"
    assert not writes(env.audit)


def test_send_reply_validation(env):
    assert env.tb.send_reply("TCK-9001", " ", "k").error == "invalid_input"
    assert env.tb.send_reply("TCK-9001", "x", " ").error == "invalid_input"


def test_create_ticket(env):
    r = env.tb.create_ticket("Follow up", "high", "c1")
    assert r.ok and r.data["ticket_id"].startswith("NEW-") and len(r.data["ticket_id"]) == 12
    (e,) = writes(env.audit)
    assert e["ticket_id"] == r.data["ticket_id"] and e["args"] == {"summary": "Follow up", "priority": "high"}
    dup = env.tb.create_ticket("Follow up", "high", "c1")
    assert dup.data["duplicate"] is True and len(writes(env.audit)) == 1
    for s, p in (("", "low"), ("x", "urgent")):
        r = env.tb.create_ticket(s, p, "c2")
        assert (r.ok, r.error, r.retryable) == (False, "invalid_input", False)


def test_refund_amount_boundaries(env):
    lim = env.settings.refund_limit
    for bad in (0, -1, float("nan"), float("inf")):
        r = env.tb.issue_refund("CUST-1001", "TCK-9001", bad, "dup", f"b{bad}")
        assert (r.ok, r.error, r.retryable) == (False, "invalid_amount", False)
    r = env.tb.issue_refund("CUST-1001", "TCK-9001", lim + 0.01, "dup", "o")
    assert (r.ok, r.error, r.retryable) == (False, "over_limit", False)
    assert not writes(env.audit)
    assert env.tb.issue_refund("CUST-1001", "TCK-9001", lim, "dup", "ok").ok
    (e,) = writes(env.audit)
    assert e["tool"] == "issue_refund" and e["args"]["amount"] == lim


def test_refund_unknown_customer_or_ticket(env):
    r = env.tb.issue_refund("CUST-0000", "TCK-9001", 10, "x", "a")
    assert (r.error, r.retryable) == ("not_found", False)
    r = env.tb.issue_refund("CUST-1001", "TCK-0", 10, "x", "b")
    assert (r.error, r.retryable) == ("not_found", False)
    assert env.tb.issue_refund("CUST-1001", "TCK-9001", 10, "x", "").error == "invalid_input"


def test_unhashable_priority_is_invalid_input(env):
    for p in (["low"], {"a": 1}):
        r = env.tb.create_ticket("x", p, "kp")
        assert (r.ok, r.error, r.retryable) == (False, "invalid_input", False)


def test_mutating_returned_data_does_not_corrupt_cache(env):
    calls = (
        lambda: env.tb.search_kb("reset password"),
        lambda: env.tb.get_account("CUST-1001"),
        lambda: env.tb.get_ticket_history("CUST-1001"),
    )
    for call in calls:
        for _ in range(2):  # first pass is a miss, second a hit
            r = call()
            snapshot = copy.deepcopy(r.data)
            if isinstance(r.data, list):
                r.data.append("junk")
                r.data.clear()
            else:
                r.data["junk"] = 1
                for v in list(r.data.values()):
                    if isinstance(v, list):
                        v.append("junk")
            assert call().data == snapshot


def test_same_key_dedupes_after_restart_with_fresh_audit_log(env):
    env.tb.send_reply("TCK-9001", "hello", "k1")
    restarted = ToolBox(env.settings, env.retr, AuditLog(env.audit.path))
    again = restarted.send_reply("TCK-9001", "hello", "k1")
    assert again.ok and again.data["duplicate"] is True
    assert len(writes(AuditLog(env.audit.path))) == 1


# ---- at-most-once writes (Task 11 fix round 1, ruling R12) ----


def test_same_key_with_different_args_is_a_conflict_and_appends_nothing(env):
    assert env.tb.send_reply("TCK-9001", "hello", "k1").ok
    r = env.tb.send_reply("TCK-9001", "a different text", "k1")
    assert (r.ok, r.error, r.retryable) == (False, "idempotency_key_conflict", False)
    (e,) = writes(env.audit)
    assert e["args"]["text"] == "hello"


def test_same_key_with_a_different_tool_is_a_conflict(env):
    assert env.tb.send_reply("TCK-9001", "hello", "k1").ok
    r = env.tb.issue_refund("CUST-1001", "TCK-9001", 10.0, "dup", "k1")
    assert (r.ok, r.error, r.retryable) == (False, "idempotency_key_conflict", False)
    assert len(writes(env.audit)) == 1


def test_duplicate_only_for_identical_tool_and_args_and_reports_no_args(env):
    assert env.tb.issue_refund("CUST-1001", "TCK-9001", 25, "dup", "k1").ok
    same = env.tb.issue_refund("CUST-1001", "TCK-9001", 25.0, "dup", "k1")
    assert same.ok and same.data == {"duplicate": True, "tool": "issue_refund"}
    other = env.tb.issue_refund("CUST-1001", "TCK-9001", 30, "dup", "k1")
    assert (other.ok, other.error) == (False, "idempotency_key_conflict")
    assert [e["args"]["amount"] for e in writes(env.audit)] == [25]


class SlowFirstWrite(ToolBox):
    """The first write's side effect is held until the second call has arrived, so the two calls always overlap
    (a slow mail server); the second then waits on the write lock and finds the first one's write."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.performed = 0
        self.entered = 0
        self.both_in = threading.Event()
        self._count = threading.Lock()

    def send_reply(self, ticket_id, text, idempotency_key):
        with self._count:
            self.entered += 1
            if self.entered == 2:
                self.both_in.set()
        return super().send_reply(ticket_id, text, idempotency_key)

    def _perform(self, tool, ticket_id, args):
        self.performed += 1
        if self.performed == 1:
            assert self.both_in.wait(30.0), "the second call never arrived"


def test_concurrent_writes_with_one_key_execute_once(env):
    tb = SlowFirstWrite(env.settings, env.retr, env.audit)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(tb.send_reply, "TCK-9001", "hello", "k1")
        second = pool.submit(tb.send_reply, "TCK-9001", "hello", "k1")
        results = [first.result(timeout=60), second.result(timeout=60)]
    assert tb.entered == 2
    assert all(r.ok for r in results)
    assert sorted(r.data["duplicate"] for r in results) == [False, True]
    assert tb.performed == 1
    assert len(writes(env.audit)) == 1

from supportsage_agent.config import Settings
from supportsage_agent.mockdata import load_accounts, load_history
from supportsage_agent.results import ToolResult

PLANS = {"Free", "Pro", "Business"}


def test_accounts_have_required_fields():
    accounts = load_accounts(Settings())
    assert accounts
    for cid, acct in accounts.items():
        assert acct["customer_id"] == cid
        assert acct["name"]
        assert acct["plan"] in PLANS
        assert acct["status"]
        assert isinstance(acct["last_charge"]["amount"], (int, float))
        assert acct["last_charge"]["date"]


def test_at_least_eight_customers_including_duplicate_charge_case():
    accounts = load_accounts(Settings())
    assert len(accounts) >= 8
    dupes = [a for a in accounts.values() if len(a.get("charges", [])) >= 2
             and len({c["amount"] for c in a["charges"]}) < len(a["charges"])]
    assert dupes, "need a customer with two charges of the same amount"
    assert any(a["plan"] == "Business" and a["last_charge"]["amount"] > Settings().refund_limit
               for a in accounts.values())
    assert any(a.get("preferences") for a in accounts.values())
    assert any(a["plan"] == "Free" for a in accounts.values())


def test_history_keys_subset_of_accounts():
    s = Settings()
    accounts, history = load_accounts(s), load_history(s)
    assert set(history) <= set(accounts)
    assert sum(1 for c in accounts if not history.get(c)) >= 2
    ids = []
    for tickets in history.values():
        assert len(tickets) <= 3
        for t in tickets:
            assert {"ticket_id", "date", "summary", "outcome"} <= set(t)
            ids.append(t["ticket_id"])
    assert len(ids) == len(set(ids))
    assert not any(i.startswith("TCK-") for i in ids)


def test_tool_result_defaults_and_roundtrip():
    r = ToolResult(ok=True, data={"a": 1})
    assert r.retryable is True and r.error is None
    assert ToolResult(**r.model_dump()) == r
    f = ToolResult(ok=False, error="down", retryable=False)
    assert f.model_dump() == {"ok": False, "data": None, "error": "down", "retryable": False}

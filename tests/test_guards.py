import asyncio
import copy
import math
from dataclasses import replace
from types import SimpleNamespace

import pytest

from supportsage_agent.audit import AuditLog
from supportsage_agent.config import Settings
from supportsage_agent.guards import (
    INJECTED,
    WRITE_TOOLS,
    evidence_ok,
    inject_args,
    is_write,
    model_tool_specs,
    refund_check,
    search_allowed,
    validate_call,
)
from supportsage_agent.tool_loader import open_tools
from supportsage_agent.toolbox import ToolBox


def test_refund_check_boundaries():
    for bad in (0, -1, math.nan, math.inf, "50", True):
        assert refund_check(bad, 200.0) == "invalid"
    assert refund_check(200.0, 200.0) == "ok"
    assert refund_check(200.01, 200.0) == "over_limit"


def test_refund_check_amount_not_representable_as_finite_float_is_invalid():
    # Task 12 fix round 1: an int too large for a float cannot be formatted or compared safely downstream, so it
    # is an invalid amount (an invalid call), not an over-limit one.
    assert refund_check(10**400, 200.0) == "invalid"
    assert refund_check(-(10**400), 200.0) == "invalid"
    assert refund_check(10**20, 200.0) == "over_limit"  # large but representable
    assert refund_check(1e308, 200.0) == "over_limit"


class _Retriever:
    def retrieve(self, query, mode="hybrid_rerank"):
        return SimpleNamespace(chunks=[])


@pytest.fixture(scope="module")
def tools(tmp_path_factory):
    settings = replace(Settings(), audit_path=tmp_path_factory.mktemp("g") / "audit.jsonl")
    box = ToolBox(settings, _Retriever(), AuditLog(settings.audit_path))

    async def go():
        async with open_tools(settings, in_process=True, toolbox=box) as ts:
            return list(ts)

    return asyncio.run(go())


def _call(name, **args):
    return {"name": name, "args": args, "id": "c1", "type": "tool_call"}


def _inject(call, key="key-1"):
    return inject_args(call, customer_id="CUST-1", ticket_id="TCK-1", idempotency_key=key)


def test_write_tools_and_is_write():
    assert WRITE_TOOLS == {"send_reply": 2, "create_ticket": 2, "issue_refund": 3}
    assert INJECTED == {"customer_id", "ticket_id", "idempotency_key"}
    assert is_write("issue_refund") and is_write("send_reply") and is_write("create_ticket")
    assert not is_write("search_kb") and not is_write("nope")
    assert not is_write(None) and not is_write(3) and not is_write(["send_reply"])


def test_inject_overrides_model_supplied_customer_id():
    out = _inject(_call("get_account", customer_id="CUST-EVIL"))
    assert out["args"] == {"customer_id": "CUST-1"}
    out = _inject(_call("issue_refund", customer_id="X", ticket_id="Y", amount=5, reason="r", idempotency_key="Z"))
    assert out["args"] == {
        "customer_id": "CUST-1",
        "ticket_id": "TCK-1",
        "idempotency_key": "key-1",
        "amount": 5,
        "reason": "r",
    }


def test_inject_adds_idempotency_key_only_to_writes():
    assert _inject(_call("send_reply", text="hi"))["args"] == {
        "text": "hi",
        "ticket_id": "TCK-1",
        "idempotency_key": "key-1",
    }
    assert _inject(_call("create_ticket", summary="s", priority="high"))["args"]["idempotency_key"] == "key-1"
    for name in ("search_kb", "get_account", "get_ticket_history"):
        assert "idempotency_key" not in _inject(_call(name, idempotency_key="sneaky"), key=None)["args"]


def test_inject_does_not_mutate_input_and_keeps_call_fields():
    call = _call("get_account", customer_id="EVIL")
    snapshot = copy.deepcopy(call)
    out = _inject(call)
    assert call == snapshot
    assert out is not call and out["args"] is not call["args"]
    assert out["id"] == "c1" and out["type"] == "tool_call" and out["name"] == "get_account"


def test_inject_write_without_key_raises():
    for name in WRITE_TOOLS:
        with pytest.raises(ValueError):
            _inject(_call(name), key=None)


def test_inject_drops_injected_names_the_tool_does_not_take():
    assert _inject(_call("search_kb", query="q", customer_id="X", ticket_id="Y"))["args"] == {"query": "q"}
    assert "customer_id" not in _inject(_call("send_reply", text="t", customer_id="X"))["args"]
    assert "ticket_id" not in _inject(_call("create_ticket", summary="s", priority="p", ticket_id="X"))["args"]
    assert "ticket_id" not in _inject(_call("get_ticket_history", ticket_id="X"))["args"]


def test_inject_unknown_tool_returns_unchanged_copy():
    call = _call("mystery", a=1, customer_id="X")
    out = _inject(call)
    assert out == call and out is not call and out["args"] is not call["args"]


EXPECTED_VISIBLE = {
    "search_kb": {"query"},
    "get_account": set(),
    "get_ticket_history": set(),
    "send_reply": {"text"},
    "create_ticket": {"summary", "priority"},
    "issue_refund": {"amount", "reason"},
}


def test_model_specs_hide_injected_arguments(tools):
    specs = model_tool_specs(tools)
    assert {s["function"]["name"] for s in specs} == set(EXPECTED_VISIBLE)
    for spec in specs:
        assert spec["type"] == "function"
        fn = spec["function"]
        assert fn["description"]
        params = fn["parameters"]
        assert set(params.get("properties", {})) == EXPECTED_VISIBLE[fn["name"]]
        assert not (set(params.get("required", [])) & INJECTED)
        assert set(params.get("required", [])) <= set(params.get("properties", {}))


def test_model_specs_amount_has_numeric_type(tools):
    refund = next(s for s in model_tool_specs(tools) if s["function"]["name"] == "issue_refund")
    assert refund["function"]["parameters"]["properties"]["amount"]["type"] == "number"


def test_model_specs_do_not_mutate_tool_schemas(tools):
    before = [t.args_schema.model_json_schema() for t in tools]
    model_tool_specs(tools)
    model_tool_specs(tools)
    assert before == [t.args_schema.model_json_schema() for t in tools]


def test_model_specs_handle_dict_schema_and_keep_existing_amount_description():
    fake = SimpleNamespace(
        name="issue_refund",
        description="d",
        args_schema={
            "type": "object",
            "properties": {
                "customer_id": {"type": "string"},
                "amount": {"description": "mine"},
                "reason": {"type": "string"},
                "idempotency_key": {"type": "string"},
            },
            "required": ["customer_id", "amount", "reason", "idempotency_key"],
        },
    )
    params = model_tool_specs([fake])[0]["function"]["parameters"]
    assert set(params["properties"]) == {"amount", "reason"}
    assert params["required"] == ["amount", "reason"]
    assert params["properties"]["amount"]["type"] == "number"
    assert params["properties"]["amount"]["description"] == "mine"


def test_validate_rejects_unknown_tool(tools):
    assert validate_call(_call("drop_tables"), tools)


def test_validate_rejects_missing_required_argument(tools):
    assert validate_call(_call("search_kb"), tools)
    assert validate_call(_call("issue_refund", amount=5), tools)


def test_validate_accepts_correct_calls(tools):
    assert validate_call(_call("search_kb", query="refund policy"), tools) is None
    assert validate_call(_call("get_account"), tools) is None
    assert validate_call(_call("issue_refund", amount=25.5, reason="late"), tools) is None
    assert validate_call(_call("create_ticket", summary="s", priority="high"), tools) is None


def test_validate_rejects_wrong_type(tools):
    assert validate_call(_call("issue_refund", amount="lots", reason="r"), tools)
    assert validate_call(_call("search_kb", query=5), tools)


def test_validate_rejects_unknown_argument(tools):
    assert validate_call(_call("search_kb", query="q", extra="x"), tools)


def test_validate_rejects_non_dict_args(tools):
    for bad in ("query=x", None, ["q"], 3):
        call = _call("search_kb")
        call["args"] = bad
        assert validate_call(call, tools)


def test_validate_tolerates_model_supplied_injected_names(tools):
    assert validate_call(_call("get_account", customer_id="CUST-9"), tools) is None
    assert validate_call(_call("send_reply", text="t", ticket_id="T", idempotency_key="k"), tools) is None


def test_validate_never_raises(tools):
    for garbage in (None, 5, "x", [], {}, {"name": None}, {"name": "search_kb"}, {"name": ["a"], "args": {}}):
        assert isinstance(validate_call(garbage, tools), str)
    assert isinstance(validate_call(_call("search_kb", query="q"), None), str)


def test_validate_without_jsonschema_checks_names_only(tools, monkeypatch):
    import builtins

    real = builtins.__import__

    def fake(name, *a, **k):
        if name == "jsonschema":
            raise ImportError(name)
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake)
    assert validate_call(_call("issue_refund", amount="lots", reason="r"), tools) is None
    assert validate_call(_call("issue_refund", reason="r"), tools)
    assert validate_call(_call("search_kb", query="q", extra=1), tools)


def test_search_allowed_stops_at_cap():
    assert [search_allowed(n) for n in range(5)] == [True, True, True, False, False]
    assert search_allowed(-1) is True
    assert search_allowed(1, cap=1) is False
    assert search_allowed("2") is False and search_allowed(None) is False


def test_evidence_ok_boundary():
    assert evidence_ok(-3.0) is True
    assert evidence_ok(-3.01) is False
    assert evidence_ok(0.5) is True
    assert evidence_ok(None) is False
    assert evidence_ok(-2.0, threshold=-1.0) is False


def test_evidence_ok_rejects_nan_and_non_numbers():
    assert evidence_ok(math.nan) is False
    assert evidence_ok("1.0") is False
    assert evidence_ok(True) is False


def test_guards_against_real_mcp_stdio_tools(tmp_path):
    """The stdio server's tools carry dict schemas (amount is title-only); guards must handle them."""
    import json

    settings = replace(Settings(), audit_path=tmp_path / "audit.jsonl")

    async def go():
        async with open_tools(settings) as ts:
            return list(ts)

    real = asyncio.run(go())
    assert all(isinstance(t.args_schema, dict) for t in real)
    specs = model_tool_specs(real)
    assert {s["function"]["name"]: set(s["function"]["parameters"]["properties"]) for s in specs} == EXPECTED_VISIBLE
    refund = next(s for s in specs if s["function"]["name"] == "issue_refund")["function"]["parameters"]
    assert refund["properties"]["amount"]["type"] == "number"
    assert set(refund["required"]) == {"amount", "reason"}
    text = json.dumps(specs)
    for name in INJECTED:
        assert name not in text
    assert validate_call(_call("issue_refund", amount=25.5, reason="late"), real) is None
    assert validate_call(_call("issue_refund", amount="lots", reason="late"), real)
    assert validate_call(_call("issue_refund", reason="late"), real)
    assert validate_call(_call("get_account", customer_id="CUST-9"), real) is None

"""Deterministic guard functions enforced in code, never by the model."""

from __future__ import annotations

import copy
import math
from typing import Any, Literal

from langchain_core.tools import BaseTool

WRITE_TOOLS = {"send_reply": 2, "create_ticket": 2, "issue_refund": 3}  # tool name -> risk tier
INJECTED = {"customer_id", "ticket_id", "idempotency_key"}
_INJECTED_BY_TOOL: dict[str, set[str]] = {
    "search_kb": set(),
    "get_account": {"customer_id"},
    "get_ticket_history": {"customer_id"},
    "send_reply": {"ticket_id", "idempotency_key"},
    "create_ticket": {"idempotency_key"},
    "issue_refund": {"customer_id", "ticket_id", "idempotency_key"},
}
_AMOUNT_SCHEMA = {"type": "number", "description": "Refund amount in dollars (positive number)"}


def refund_check(amount: object, limit: float) -> Literal["ok", "over_limit", "invalid"]:
    """Classify a proposed refund amount against the limit."""
    if isinstance(amount, bool) or not isinstance(amount, (int, float)):
        return "invalid"
    try:
        as_float = float(amount)  # an int too large for a float cannot be shown or compared safely downstream
    except OverflowError:
        return "invalid"
    if not math.isfinite(as_float) or amount <= 0:
        return "invalid"
    return "over_limit" if amount > limit else "ok"


_INT64 = 2**63


def oversized_int(value: object) -> bool:
    """True when the value holds (at any depth) an int the checkpointer cannot store (beyond 64 bits)."""
    if isinstance(value, int) and not isinstance(value, bool):
        return abs(value) >= _INT64
    if isinstance(value, dict):
        return any(oversized_int(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return any(oversized_int(v) for v in value)
    return False


def is_write(name: object) -> bool:
    """True only for the three write tools."""
    return isinstance(name, str) and name in WRITE_TOOLS


def inject_args(call: dict, *, customer_id: str, ticket_id: str, idempotency_key: str | None) -> dict:
    """Return a new tool call whose trusted arguments come from code, never from the model."""
    out = {**call, "args": dict(call.get("args") or {})}
    name = call.get("name")
    if name not in _INJECTED_BY_TOOL:
        return out
    if is_write(name) and idempotency_key is None:
        raise ValueError(f"write tool {name} requires a code-generated idempotency key")
    trusted = {"customer_id": customer_id, "ticket_id": ticket_id, "idempotency_key": idempotency_key}
    args = {k: v for k, v in out["args"].items() if k not in INJECTED}
    for key in _INJECTED_BY_TOOL[name]:
        args[key] = trusted[key]
    out["args"] = args
    return out


def _tool_schema(tool: Any) -> dict:
    """A deep copy of the tool's JSON schema (pydantic model or dict, as MCP tools carry)."""
    schema = tool.args_schema
    if isinstance(schema, dict):
        return copy.deepcopy(schema)
    if schema is not None and hasattr(schema, "model_json_schema"):
        return copy.deepcopy(schema.model_json_schema())
    return {"type": "object", "properties": {}}


def _visible_schema(tool: Any) -> dict:
    """The tool's schema as the model sees it: injected arguments removed, refund amount typed."""
    schema = _tool_schema(tool)
    props = {k: v for k, v in (schema.get("properties") or {}).items() if k not in INJECTED}
    schema["properties"] = props
    schema["required"] = [r for r in (schema.get("required") or []) if r not in INJECTED]
    amount = props.get("amount")
    if getattr(tool, "name", None) == "issue_refund" and isinstance(amount, dict) and "type" not in amount:
        props["amount"] = {**_AMOUNT_SCHEMA, **({"description": amount["description"]} if amount.get("description") else {})}
    schema.setdefault("type", "object")
    return schema


def model_tool_specs(tools: list[BaseTool]) -> list[dict]:
    """OpenAI function specs for the model, with code-injected arguments hidden."""
    return [
        {
            "type": "function",
            "function": {"name": t.name, "description": t.description, "parameters": _visible_schema(t)},
        }
        for t in tools
    ]


def validate_call(call: dict, tools: list[BaseTool]) -> str | None:
    """Error text for a malformed model tool call, else None. Never raises."""
    try:
        name = call.get("name") if isinstance(call, dict) else None
        tool = next((t for t in tools if t.name == name), None) if isinstance(name, str) else None
        if tool is None:
            return f"unknown tool: {name!r}"
        args = call.get("args")
        if not isinstance(args, dict):
            return f"arguments for {name} must be an object"
        schema = _visible_schema(tool)
        props = schema["properties"]
        unknown = sorted(str(k) for k in args if k not in props and k not in INJECTED)
        if unknown:
            return f"unknown argument(s) for {name}: {', '.join(unknown)}"
        visible = {k: v for k, v in args.items() if k in props}
        missing = [r for r in schema["required"] if r not in visible]
        if missing:
            return f"missing required argument(s) for {name}: {', '.join(missing)}"
        try:
            import jsonschema
        except ImportError:
            return None
        try:
            jsonschema.validate(visible, schema)
        except jsonschema.ValidationError as exc:
            return f"invalid arguments for {name}: {exc.message}"
        return None
    except Exception as exc:  # noqa: BLE001 - validation must never raise
        return f"invalid tool call: {type(exc).__name__}"


def search_allowed(search_count: int, cap: int = 3) -> bool:
    """True while fewer than `cap` searches have been made."""
    if isinstance(search_count, bool) or not isinstance(search_count, int):
        return False
    return search_count < cap


def evidence_ok(best_rerank: float | None, threshold: float = -3.0) -> bool:
    """True when the best rerank score meets the threshold; None, NaN and non-numbers fail."""
    if isinstance(best_rerank, bool) or not isinstance(best_rerank, (int, float)):
        return False
    if isinstance(best_rerank, float) and math.isnan(best_rerank):
        return False
    return best_rerank >= threshold

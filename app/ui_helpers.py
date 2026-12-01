"""Shared helpers for the Streamlit pages: the factories tests replace, and plain formatting functions.

Both pages put this folder on `sys.path` and `import ui_helpers`, so a test that patches `ui_helpers.get_service`
or `ui_helpers.get_settings` reaches the page scripts.
"""

from __future__ import annotations

import json
import math
from typing import Any

import streamlit as st
from langchain_core.messages import AIMessage, ToolMessage

from supportsage_agent import config
from supportsage_agent.guards import INJECTED

OUTCOME_LABELS = {
    "resolved_by_human": "Resolved by human",
    "guess_right": "Agent's guess was right",
    "guess_wrong": "Agent's guess was wrong",
    "reassigned": "Reassigned",
}
HIDDEN_ARGS = INJECTED | {"approval_id"}  # never shown: ids filled by code and idempotency keys
MAX_VALUE = 60


def get_settings():
    return config.get_settings()


@st.cache_resource(show_spinner="Starting the agent (MCP tool server, checkpointer)...")
def _cached_service():
    from supportsage_agent.service import AgentService

    return AgentService(get_settings())


def get_service():
    """The one AgentService of this Streamlit process (tests replace this function)."""
    return _cached_service()


def short(value: Any, limit: int = MAX_VALUE) -> str:
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def short_args(args: dict | None) -> str:
    shown = {k: v for k, v in (args or {}).items() if k not in HIDDEN_ARGS}
    return ", ".join(f"{k}={short(v, 40)}" for k, v in shown.items())


def score(value: Any) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return "n/a"
    return f"{value:.2f}"


def steps(messages: list) -> list[dict]:
    """The agent's tool calls in order: `{name, args, status, detail}`. `status` is ok, error or proposed (a write
    awaiting approval has no result yet). Only tool names, short model-visible arguments and short results are
    kept: no system prompt (it is never stored in the messages), no ids, no keys."""
    results = {m.tool_call_id: m for m in messages if isinstance(m, ToolMessage)}
    out = []
    for m in messages:
        if not isinstance(m, AIMessage):
            continue
        for call in m.tool_calls:
            res = results.get(call.get("id"))
            if res is None:
                status, detail = "proposed", "awaiting approval"
            elif res.status == "error":
                status, detail = "error", short(res.content, 90)
            else:
                status, detail = "ok", ""
            out.append({"name": call.get("name"), "args": short_args(call.get("args")), "status": status, "detail": detail})
    return out


def ticket_text(messages: list) -> str:
    """The customer's ticket text (the first message, without the template's first line)."""
    first = messages[0].content if messages else ""
    text = first if isinstance(first, str) else ""
    head, _, rest = text.partition("\n")
    return rest.strip() if head.lower().startswith("customer ticket") else text.strip()


def final_answer(messages: list) -> str | None:
    """The agent's last plain text message, if it ended with one."""
    for m in reversed(messages):
        if isinstance(m, AIMessage) and not m.tool_calls and isinstance(m.content, str) and m.content.strip():
            return m.content.strip()
    return None


def seconds(value: Any) -> str:
    return f"{value:.1f} s" if isinstance(value, (int, float)) and not isinstance(value, bool) else "n/a"


def dollars(value: Any) -> str:
    return f"${value:.4f}" if isinstance(value, (int, float)) and not isinstance(value, bool) else "n/a"

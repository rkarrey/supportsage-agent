"""Shared helpers for the Streamlit pages: the factories tests replace, and plain formatting functions.

Both pages put this folder on `sys.path` and `import ui_helpers`, so a test that patches `ui_helpers.get_service`
or `ui_helpers.get_settings` reaches the page scripts.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import math
import re
from typing import Any

import streamlit as st
from langchain_core.messages import AIMessage, ToolMessage

from supportsage_agent import config
from supportsage_agent.control import ControlFlags
from supportsage_agent.guards import INJECTED
from supportsage_agent.service_runtime import ServiceClosedError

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
    """The agent's closing text: the last message, when it is a plain AI message (never an earlier one)."""
    m = messages[-1] if messages else None
    if isinstance(m, AIMessage) and not m.tool_calls and isinstance(m.content, str) and m.content.strip():
        return m.content.strip()
    return None


_MD_PUNCT = re.compile(r"([!-/:-@\[-`{-~])")


def esc(value: Any) -> str:
    """Escape every ASCII punctuation character for Streamlit markdown, so untrusted text (customer, model, tool
    output) can never form a link, an image, a heading or other markup. Use it for any untrusted fragment placed in
    st.markdown, st.caption, st.warning, st.error, button or expander labels; prefer st.text for longer text."""
    return _MD_PUNCT.sub(r"\\\1", str(value))


SERVICE_ERRORS = (ValueError, TimeoutError, concurrent.futures.CancelledError, asyncio.CancelledError,
                  ServiceClosedError)


def safe_call(fn, *args, **kwargs) -> tuple[Any, str | None]:
    """Call a service method; return (value, None), or (None, a message for the page) on an expected failure."""
    try:
        return fn(*args, **kwargs), None
    except (concurrent.futures.CancelledError, asyncio.CancelledError):
        return None, "The request was cancelled (the agent service is restarting or closing). Reload the page."
    except ServiceClosedError:
        return None, "The agent service is closed. Reload the page to start it again."
    except (ValueError, TimeoutError) as exc:
        return None, str(exc)


def read_pause(settings) -> tuple[bool, str | None]:
    """The supervisor pause flag, read directly from SQLite (cheap, no service call). An unreadable flag counts as
    paused, as it does for the agent (fail closed)."""
    try:
        return ControlFlags(settings.state_db).is_paused(), None
    except Exception as exc:  # noqa: BLE001 - shown on the page, type only
        return True, f"The pause flag cannot be read ({type(exc).__name__}); the agent treats this as paused."


def seconds(value: Any) -> str:
    return f"{value:.1f} s" if isinstance(value, (int, float)) and not isinstance(value, bool) else "n/a"


def dollars(value: Any) -> str:
    return f"${value:.4f}" if isinstance(value, (int, float)) and not isinstance(value, bool) else "n/a"

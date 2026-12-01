"""SupportSage MCP server: the six agent tools over stdio.

Run directly (the agent starts it as a child process) or inspect with `uv run mcp dev mcp_server/server.py`.
Environment overrides: SUPPORTSAGE_AUDIT_PATH, SUPPORTSAGE_MOCK_DIR; SUPPORTSAGE_FAIL_GET_ACCOUNT=1 makes
get_account fail on demand. Starting the server needs no index and no network: the retriever is built on the
first search_kb call.
"""

from __future__ import annotations

import os
import sys
import threading
from dataclasses import replace
from pathlib import Path
from typing import Any

# Make the package importable when the script is started directly by path.
_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from mcp.server.mcpserver import MCPServer  # noqa: E402

from supportsage_agent.audit import AuditLog  # noqa: E402
from supportsage_agent.config import Settings, get_settings  # noqa: E402
from supportsage_agent.tool_docs import TOOL_DOCS  # noqa: E402
from supportsage_agent.toolbox import ToolBox  # noqa: E402

mcp = MCPServer("supportsage_tools", version="0.1.0")


class LazyRetriever:
    """Builds the real retriever on first use so the server starts without an index or network."""

    def __init__(self, settings: Settings):
        self._settings = settings
        self._retriever = None
        self._lock = threading.Lock()  # FastMCP runs sync tools in a thread pool: build at most once

    def retrieve(self, query: str, mode: str = "hybrid_rerank"):
        if self._retriever is None:
            with self._lock:
                if self._retriever is None:  # double check: another thread may have built it while we waited
                    from supportsage_agent.retrieval.retriever import build_retriever

                    self._retriever = build_retriever(self._settings)
        return self._retriever.retrieve(query, mode=mode)


def build_toolbox(settings: Settings | None = None) -> ToolBox:
    """Build a ToolBox. Without `settings`, use the environment (and the optional path overrides)."""
    if settings is None:
        settings = get_settings()
        overrides: dict[str, Any] = {}
        if os.environ.get("SUPPORTSAGE_AUDIT_PATH"):
            overrides["audit_path"] = Path(os.environ["SUPPORTSAGE_AUDIT_PATH"])
        if os.environ.get("SUPPORTSAGE_MOCK_DIR"):
            overrides["mock_dir"] = Path(os.environ["SUPPORTSAGE_MOCK_DIR"])
        settings = replace(settings, **overrides)
    return ToolBox(settings, LazyRetriever(settings), AuditLog(settings.audit_path))


_box: ToolBox | None = None


def box() -> ToolBox:
    global _box
    if _box is None:
        _box = build_toolbox()
    return _box


@mcp.tool(description=TOOL_DOCS["search_kb"])
def search_kb(query: str) -> dict:
    return box().search_kb(query).model_dump()


@mcp.tool(description=TOOL_DOCS["get_account"])
def get_account(customer_id: str) -> dict:
    return box().get_account(customer_id).model_dump()


@mcp.tool(description=TOOL_DOCS["get_ticket_history"])
def get_ticket_history(customer_id: str) -> dict:
    return box().get_ticket_history(customer_id).model_dump()


@mcp.tool(description=TOOL_DOCS["send_reply"])
def send_reply(ticket_id: str, text: str, idempotency_key: str) -> dict:
    return box().send_reply(ticket_id, text, idempotency_key).model_dump()


@mcp.tool(description=TOOL_DOCS["create_ticket"])
def create_ticket(summary: str, priority: str, idempotency_key: str) -> dict:
    return box().create_ticket(summary, priority, idempotency_key).model_dump()


@mcp.tool(description=TOOL_DOCS["issue_refund"])
def issue_refund(customer_id: str, ticket_id: str, amount: Any, reason: str, idempotency_key: str) -> dict:
    return box().issue_refund(customer_id, ticket_id, amount, reason, idempotency_key).model_dump()


if __name__ == "__main__":
    mcp.run(transport="stdio")

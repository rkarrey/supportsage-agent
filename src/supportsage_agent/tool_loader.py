"""Load the six agent tools: over MCP (default) or in-process (development switch)."""

from __future__ import annotations

import inspect
import json
import os
import sys
import typing
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import ValidationError, create_model

from .results import ToolResult
from .tool_docs import TOOL_DOCS
from .toolbox import ToolBox

SERVER_PATH = Path(__file__).resolve().parents[2] / "mcp_server" / "server.py"
TOOL_NAMES = tuple(TOOL_DOCS)


def _malformed() -> ToolResult:
    return ToolResult(ok=False, error="malformed_tool_output", retryable=True)


def _block_text(block: Any) -> str | None:
    text = block.get("text") if isinstance(block, dict) else getattr(block, "text", None)
    return text if isinstance(text, str) else None


def as_tool_result(raw: Any) -> ToolResult:
    """Turn whatever a tool returned (ToolResult, dict, JSON string, MCP content blocks) into a ToolResult.

    Never raises: anything unparseable becomes a retryable `malformed_tool_output` failure.
    """
    try:
        if isinstance(raw, ToolResult):
            return raw
        if isinstance(raw, (list, tuple)):
            texts = [_block_text(b) for b in raw]
            if not texts or any(t is None for t in texts):
                return _malformed()
            raw = "".join(texts)  # type: ignore[arg-type]
        if isinstance(raw, (str, bytes)):
            raw = json.loads(raw)
        if isinstance(raw, dict) and isinstance(raw.get("ok"), bool):
            return ToolResult(**raw)
        return _malformed()
    except (ValueError, TypeError, ValidationError):
        return _malformed()


def _child_env(settings) -> dict[str, str]:
    """Environment for the server process. The MCP client starts the child with a minimal environment, so
    anything the server needs must be passed explicitly. API keys are not passed: the server reads .env itself."""
    env = {k: v for k, v in os.environ.items() if k.startswith("SUPPORTSAGE_")}
    env["SUPPORTSAGE_AUDIT_PATH"] = str(settings.audit_path)
    env["SUPPORTSAGE_MOCK_DIR"] = str(settings.mock_dir)
    return env


def _local_tools(toolbox: ToolBox) -> list[BaseTool]:
    tools: list[BaseTool] = []
    for name, description in TOOL_DOCS.items():
        method = getattr(toolbox, name)
        hints = typing.get_type_hints(getattr(ToolBox, name))
        fields = {
            p: (hints.get(p, Any), ... if prm.default is inspect.Parameter.empty else prm.default)
            for p, prm in inspect.signature(method).parameters.items()
        }

        def run(_method=method, **kwargs: Any) -> dict:
            return _method(**kwargs).model_dump()

        tools.append(
            StructuredTool.from_function(
                func=run, name=name, description=description, args_schema=create_model(f"{name}_args", **fields)
            )
        )
    return tools


@asynccontextmanager
async def open_tools(settings, in_process: bool = False, toolbox: ToolBox | None = None) -> AsyncIterator[list[BaseTool]]:
    """Yield the six tools. Default: start the MCP server as a child process (stdio) and load its tools."""
    if in_process:
        if toolbox is None:
            from mcp_server.server import build_toolbox

            toolbox = build_toolbox(settings)
        yield _local_tools(toolbox)
        return

    from fastmcp.client.transports import PythonStdioTransport
    from langchain.mcp import MCPAdapter

    transport = PythonStdioTransport(SERVER_PATH, env=_child_env(settings), python_cmd=sys.executable, keep_alive=False)
    async with MCPAdapter(transport) as adapter:
        yield await adapter.list_tools()

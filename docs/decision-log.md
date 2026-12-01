# Decision log

## 2026-11-30: Task 1 gate spikes

- **Tool-calling spike** (`spikes/tool_calling_spike.py`): model `Qwen/Qwen3-30B-A3B-Instruct-2507` on Nebius, 10 scripted prompts across the six tools, score 10/10, PASS (gate is 9/10). The model stays as in Week 2; no fallback model needed.
- **MCP-in-StateGraph spike** (`spikes/mcp_in_graph_spike.py`): tool loaded through `langchain.mcp.MCPAdapter` (stdio, `MCPServer` from `mcp.server.mcpserver`) and called through `langgraph.prebuilt.ToolNode` in a two-node `StateGraph`. PASS on first run; the `langchain-mcp-adapters` fallback was not needed. `langchain.mcp` emits a `LangChainBetaWarning` as expected; versions are pinned in `uv.lock`.
- Scaffold note: added a stub `src/supportsage_agent/__init__.py` and `README.md` so the hatchling build backend can install the project.

## 2026-11-30: Task 5 MCP server and tool loader

- `mcp_server/server.py` exposes the six tools (same names and argument names as `ToolBox`), each returning `ToolResult.model_dump()`. Descriptions live in `src/supportsage_agent/tool_docs.py` so the MCP tools and the in-process development tools share identical text.
- Environment reaches the child process explicitly. The MCP stdio client starts the child with a minimal environment, so `open_tools` passes every `SUPPORTSAGE_*` variable plus `SUPPORTSAGE_AUDIT_PATH` and `SUPPORTSAGE_MOCK_DIR` taken from `Settings`. API keys are not passed; the server loads `.env` itself on the first `search_kb`. Proven by `test_failure_flag_reaches_server_process` and `test_audit_and_mock_overrides_reach_server_process`.
- The real adapter tool returns a list of text content blocks holding the JSON of the `ToolResult`; `tool_loader.as_tool_result` parses that (and `ToolResult`, dict, JSON string) and maps anything malformed to a retryable `malformed_tool_output`.
- `amount` on `issue_refund` is typed `Any` so a bad amount reaches `ToolBox` and comes back as a structured `invalid_amount` instead of a protocol validation error.
- `LangChainBetaWarning` for `langchain.mcp` is filtered narrowly in `pyproject.toml`.
- **MCP Inspector: not run.** Node.js/npx is not installed on this machine (`uv run mcp dev` fails with "npx not found"), so neither the Inspector UI nor its CLI mode was used. Manual check for the user once Node is installed: `uv run mcp dev mcp_server/server.py`, then confirm six tools list and `get_account` with `{"customer_id": "CUST-1001"}` returns `ok: true`. Covered meanwhile by the offline MCP tests, which list the tools and call them through a real stdio child process.
- Live tests (Nebius API, real index) are deselected by default via `addopts = "-m 'not live'"` in `pyproject.toml`. Run them with `uv run pytest -m live`.
- `open_tools(settings, in_process=True)` without a toolbox now builds it from the given `settings` (the environment overrides apply only to the server process).

# Decision log

## 2026-11-30: Task 1 gate spikes

- **Tool-calling spike** (`spikes/tool_calling_spike.py`): model `Qwen/Qwen3-30B-A3B-Instruct-2507` on Nebius, 10 scripted prompts across the six tools, score 10/10, PASS (gate is 9/10). The model stays as in Week 2; no fallback model needed.
- **MCP-in-StateGraph spike** (`spikes/mcp_in_graph_spike.py`): tool loaded through `langchain.mcp.MCPAdapter` (stdio, `MCPServer` from `mcp.server.mcpserver`) and called through `langgraph.prebuilt.ToolNode` in a two-node `StateGraph`. PASS on first run; the `langchain-mcp-adapters` fallback was not needed. `langchain.mcp` emits a `LangChainBetaWarning` as expected; versions are pinned in `uv.lock`.
- Scaffold note: added a stub `src/supportsage_agent/__init__.py` and `README.md` so the hatchling build backend can install the project.

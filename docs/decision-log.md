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

## 2026-11-30: Task 10 agent graph, core loop

- **Files.** `agent.py` holds the public entry points (`Ticket`, `AgentResult`, `make_chat_model`, `build_agent`, `run_ticket`) and graph assembly; `agent_nodes.py` holds `AgentState` and the nodes (`AgentNodes`), split to keep each file under about 400 lines; prompt text is in `agent_prompts.py` (R10).
- **Graph.** `START -> recall_memory -> agent`; `agent -> tools | escalate`; `tools -> agent | approval | escalate`; `approval -> END` (stub until Task 11); `escalate -> save_memory -> END`. The end-of-ticket memory save is its own node so the later `resolved` path can route to it too.
- **A reply proposed with zero searches counts as no evidence.** The rerank gate (`evidence_ok(best_rerank, min_rerank_score)`) runs in code on every `send_reply` proposal before `approval`; with no search the reason is "no evidence retrieved: no search was run before the reply". Searches that returned no scored passages are also no evidence. `create_ticket` and `issue_refund` are not gated.
- **Reads before writes.** In one model message, valid reads run first (so a search in the same message counts as evidence), then only the first write is proposed. Every other call gets exactly one ToolMessage saying it was not run. The proposed write gets its ToolMessage when the human decides (Task 11).
- **`best_rerank`** is the maximum finite Python float seen across successful searches (the tool's `best_rerank` and each passage score); NaN, infinities, ints, bools and None are treated as missing.
- **Model-visible args in `pending`.** `pending["args"]` holds the model's arguments with the injected keys removed; the trusted ids and the code-generated idempotency key are injected when the write executes (Task 11).
- **Memory save guard.** Besides `CustomerMemory.save` rejecting bad kinds and over-long text, the agent only passes `preference` facts, plus `refund_issued` when an `issue_refund` is in `executed_writes`. `escalation_outcome` is never saved from the agent; it comes from the reviewer's outcome. A failure in this step is logged as `memory_save_failed` with the exception type only.
- **Audit `escalation` event** carries the full packet as well as `reason` and `low_confidence` (spec 5.3: the same data is saved to the audit log).
- **Any failed read is recorded in `failure`**, including non-retryable ones such as `not_found`; Task 12 decides which failures route to `error_fallback`.
- **Live smoke** (`test_live_model_drives_the_graph`, `@pytest.mark.live`, stub retrieval): the real model called `get_account`, searched twice and proposed `send_reply`; the run ended `awaiting_approval`.
- **Fix round 1: the search cap counts executed calls.** `search_count` now goes up for every `search_kb` call that actually runs, whether it succeeds or fails after retries. A call refused by the cap or rejected by validation does not count. `best_rerank` and `evidence` still change only on success. If every search fails, a reply proposal escalates with "no evidence retrieved: the searches returned no scored passages".

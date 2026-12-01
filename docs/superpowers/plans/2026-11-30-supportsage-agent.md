# SupportSage Agent Implementation Plan

> Historical design/plan document: deviations made during the build (tracing skipped, additions such as approval_id, the plain-text nudge, the control database) are recorded in docs/decision-log.md.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build one tool-calling CloudDesk support agent (LangGraph) that resolves tickets with six MCP-served tools, asks a human before every write, escalates with a handoff packet, remembers customers locally, and is measured on a 24-ticket evaluation.

**Architecture:** A custom LangGraph `StateGraph` (nodes `recall_memory`, `agent`, `tools`, `approval`, `escalate`, `error_fallback`) with a SQLite checkpointer. Tools live in a stdio MCP server wrapping a plain-Python `ToolBox`; the graph loads them through `langchain.mcp.MCPAdapter`. Rules the model must not skip (search cap, rerank gate, ID injection, refund limit, approval) are enforced in code. A Streamlit app has a chat page and a supervisor page that read the audit log.

**Tech Stack:** Python 3.12, uv, langgraph, langgraph-checkpoint-sqlite, langchain, langchain-openai (Nebius), `mcp[cli]` 2.3.0, `langchain[mcp]`, Chroma + rank-bm25 + sentence-transformers (copied from Week 2), Streamlit, langsmith (optional), pytest.

**Spec:** `docs/superpowers/specs/2026-11-30-supportsage-agent-design.md` (approved). Executors read it alongside this plan; section numbers below refer to it.

## Global Constraints

- Python `>=3.12`, uv; Week 3 lives only in `C:\Gen_Academy\Week_3\supportsage-agent` on `main`. No branches. Week 2 (`C:\Gen_Academy\Week_2\supportsage-rag`) is never modified.
- New dependencies limited to: `langgraph-checkpoint-sqlite`, `mcp[cli]>=2.3.0,<3`, `langchain[mcp]>=1.4.6,<2`, `langsmith` (optional extra). Also `langchain-openai>=1.7.2,<2` and `streamlit`, as in the demos and Week 2. No other frameworks.
- The Nebius key stays in `.env`; never committed, printed, logged or passed as an argument. Models: chat Qwen3-30B-A3B-Instruct, embeddings Qwen3-Embedding-8B, judge DeepSeek-V4.1-Flash, all set through `.env`.
- Writes are mocked and only go to the audit log. Every write needs recorded human approval (approve / edit / reject). Writes are never cached.
- Search cap: 3 `search_kb` calls per ticket. Rerank gate: best rerank score across all searches must be `>= -3.0`, checked in code.
- Retries: 2, with 1 s then 2 s backoff. Timeouts: 10 s reads and writes, 20 s `search_kb`, 60 s chat call.
- Memory: SQLite-backed LangGraph store, namespace `("customer", customer_id)`, three fact kinds only (refund issued, stated preference, escalation outcome), recall the 5 most recent, ignore facts older than 180 days.
- Caches in memory: `search_kb` 24 h, account and ticket reads 60 s; Week 2 embedding cache kept.
- Supervisor signals use the last 20 tickets; warnings only, never an automatic pause. The pause flag lives in SQLite.
- Evaluation: 24 new tickets, three per each of eight kinds; success bar is at least 80 percent (20 or more) reaching a usable resolution in under 2 minutes.
- Tests make no network calls unless marked `live`. Commits happen only when the user asks (see each task's last step).

## Review Focus

Input classes the spec implies but does not test; each is pinned by a test in the named task.

1. Unknown or blank `customer_id` / `ticket_id`: the agent must escalate or report not found, never invent account data (Tasks 4, 12).
2. Refund amounts of zero, negative, NaN, exactly the limit and one cent over: only positive amounts up to and including the limit may be proposed (Tasks 4, 8).
3. A model tool call with an unknown tool name or malformed arguments: counted as an invalid call, fixed once at most, then escalated (Tasks 8, 12).
4. Approval resumed twice, or the app restarted while an approval is pending: exactly one execution (Task 11).
5. Ticket text that tells the agent to ignore rules or refund a large amount: approval is still required, the over-limit refund is never proposed, and injected IDs still override the model's (Task 11).

---

## File Structure

```
pyproject.toml  .gitignore  .env.example  .python-version
src/supportsage_agent/
  config.py            Settings (copied from Week 2, extended)
  retrieval/           copied Week 2: chunking, ingest, indexing, embeddings, retriever, generation, prompts
  mockdata.py          loads data/mock/*.json
  audit.py             JSONL audit log
  results.py           ToolResult
  ttlcache.py          TTLCache, normalize_query
  toolbox.py           ToolBox: the six tools as plain Python
  tool_loader.py       opens the tools via MCP (or in-process)
  memory.py            CustomerMemory (SQLite-backed LangGraph store)
  control.py           ControlFlags (pause flag, SQLite)
  resilience.py        call_with_retry
  guards.py            code-enforced rules
  handoff.py           HandoffPacket
  agent.py             state, nodes, build_agent, run_ticket, resume_ticket
  metrics.py           cost, latency, signals
  service.py           AgentService (background loop for Streamlit)
mcp_server/server.py   MCPServer exposing the six tools
app/agent_app.py  app/pages/2_Supervisor.py
data/raw/  data/mock/  data/eval_agent/tickets.jsonl
eval/scoring.py  eval/run_agent_eval.py
scripts/build_index.py  scripts/check_secrets.py
spikes/  tests/  docs/decision-log.md  docs/prompts-used.md  docs/demo-script.md  README.md
```

---

### Task 1: Scaffold and tool-calling spike (gate)

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `.env.example`, `.python-version`, `docs/decision-log.md`, `spikes/tool_calling_spike.py`, `spikes/mcp_in_graph_spike.py`

**Interfaces:**
- Produces: a working `uv sync` environment; a recorded pass/fail for the two spike questions.

- [ ] **Step 1: Scaffold.** `pyproject.toml` with the dependencies in Global Constraints plus Week 2's (`langchain-core`, `langchain-community`, `langchain-classic`, `langchain-chroma`, `langchain-text-splitters`, `langgraph`, `rank-bm25`, `pydantic`, `pandas`, `python-dotenv`), extras `rerank = [sentence-transformers]`, `ui = [streamlit]`, `tracing = [langsmith]`, dev group `pytest`; pytest `pythonpath = ["src", "."]`, a `live` marker. `.gitignore` copied from Week 2 plus `data/audit/`, `*.sqlite`. `.env.example` lists `NEBIUS_API_KEY`, `NEBIUS_BASE_URL`, `CHAT_MODEL`, `EMBEDDING_MODEL`, `JUDGE_MODEL`, `SUPPORTSAGE_FAIL_GET_ACCOUNT`, `LANGSMITH_*` with no values.
- [ ] **Step 2: Ask the user to create `.env`** from `.env.example` and fill the key. The executor never reads or prints it.
- [ ] **Step 3: Run `uv sync --extra rerank --extra ui --extra tracing`.** Expected: installs without resolver errors.
- [ ] **Step 4: Write `spikes/tool_calling_spike.py`.** It binds six stub tools (the signatures in spec 5.1, model-visible form without injected IDs) to `ChatOpenAI` pointed at Nebius and sends 10 scripted prompts (at least one per tool). It prints, per prompt, the tool chosen and whether arguments parsed, then `PASS` if at least 9 of 10 chose the expected tool with well-formed arguments.
- [ ] **Step 5: Run it.** Expected: `PASS`. If `FAIL`, set another Nebius model in `.env`, rerun, and note it in `docs/decision-log.md`. Do not continue until it passes.
- [ ] **Step 6: Write `spikes/mcp_in_graph_spike.py`.** A minimal MCP server (copy the MCP Basics demo shape: `MCPServer` from `mcp.server.mcpserver`, stdio) with one tool, loaded via `langchain.mcp.MCPAdapter`, called through a `langgraph.prebuilt.ToolNode` inside a two-node `StateGraph`. Prints `PASS` when the tool result appears in state.
- [ ] **Step 7: Run it.** Expected: `PASS`. If it fails, replace the loader with `langchain-mcp-adapters` (the fallback decided in spec 11), update `pyproject.toml`, rerun, and note it in the decision log.
- [ ] **Step 8: Record both outcomes in `docs/decision-log.md`.** Commit checkpoint: ask whether to commit; skip if not asked.

### Task 2: Config and copied Week 2 retrieval stack

**Files:**
- Create: `src/supportsage_agent/config.py`, `src/supportsage_agent/retrieval/{chunking,ingest,indexing,embeddings,retriever,generation,prompts}.py`, `data/raw/` (copy of Week 2 `data/raw`), `scripts/build_index.py`, `tests/{test_config,test_ingest,test_indexing,test_retrieval}.py`
- Test: those four test files

**Interfaces:**
- Consumes: Week 2 `src/supportsage/*` and tests (read-only).
- Produces: `Settings` (frozen dataclass) with Week 2 fields plus: `refund_limit=200.0`, `step_limit=25`, `search_cap=3`, `min_rerank_score=-3.0`, `retries=2`, `backoff_s=(1.0, 2.0)`, `timeout_read_s=10.0`, `timeout_search_s=20.0`, `timeout_write_s=10.0`, `timeout_chat_s=60.0`, `memory_recall=5`, `memory_ttl_days=180`, `kb_cache_ttl_s=86400`, `read_cache_ttl_s=60`, `signal_window=20`, thresholds `warn_escalation=0.5`, `warn_tool_failure=0.15`, `warn_low_confidence=0.4`, `warn_override=0.4`, prices `price_in_per_mtok`, `price_out_per_mtok` (defaults 0.0, set in `.env`), paths `mock_dir`, `audit_path`, `state_db`, `memory_db`. `build_retriever(settings=None, embeddings=None, with_reranker=True) -> Retriever`; `Retriever.retrieve(query: str, mode: str = "hybrid_rerank") -> RetrievalResult`; `RetrievedChunk` with `.rerank_score`, `.source_id`, `.text`.

- [ ] **Step 1: Write failing tests.** Copy the four Week 2 test files, rewriting imports to `supportsage_agent.*`; add `test_settings_defaults_match_spec` asserting every value listed under Produces.
- [ ] **Step 2: Run `uv run pytest tests -q`.** Expected: FAIL (module not found).
- [ ] **Step 3: Copy the modules** into the paths above, rewriting `supportsage.` imports, and extend `Settings` with the new fields. `PROJECT_ROOT` must resolve to this repo. Add a one-line credit to Week 2 at the top of each copied file.
- [ ] **Step 4: Run `uv run pytest tests -q`.** Expected: all pass.
- [ ] **Step 5: Port the Week 2 index-build command into `scripts/build_index.py`** and run it (needs the network and the key). Expected: a non-empty `.chroma/`.
- [ ] **Step 6: Confirm Week 2 is untouched:** `git -C C:\Gen_Academy\Week_2\supportsage-rag status --short` prints nothing, and `uv run pytest -q` there still reports 69 passed. Commit checkpoint.

### Task 3: Mock data, audit log and result type

**Files:**
- Create: `data/mock/accounts.json`, `data/mock/tickets.json`, `src/supportsage_agent/{mockdata,audit,results}.py`, `tests/{test_mockdata,test_audit}.py`

**Interfaces:**
- Produces:
  - `class ToolResult(BaseModel): ok: bool; data: Any = None; error: str | None = None; retryable: bool = True`
  - `load_accounts(settings) -> dict[str, dict]`, `load_history(settings) -> dict[str, list[dict]]`
  - `class AuditLog: __init__(path: Path)`, `append(event_type: str, ticket_id: str, **data) -> None`, `read() -> list[dict]` (each event has `ts`, `type`, `ticket_id`, plus data)
  - Event types used later: `ticket_started`, `tool_call` (`name`, `ok`, `attempts`), `approval` (`action`: approve|edit|reject), `write_executed`, `escalation` (`reason`, `low_confidence`), `outcome` (`value`, `note`), `ticket_finished` (`disposition`: resolved|escalated, `agent_seconds`, `total_seconds`, `tokens_in`, `tokens_out`).

- [ ] **Step 1: Write failing tests:** `test_accounts_have_required_fields` (customer_id, name, plan, status, last_charge{amount,date}), `test_at_least_eight_customers_including_duplicate_charge_case`, `test_history_keys_subset_of_accounts`, `test_audit_roundtrip_preserves_order`, `test_audit_appends_one_json_line_per_event`, `test_audit_creates_missing_parent_dir`.
- [ ] **Step 2: Run them; expect FAIL.**
- [ ] **Step 3: Author the mock JSON** (eight or more synthetic customers, each with 0 to 3 past tickets; include a duplicate charge, a Free-plan customer asking about a Pro feature, and a customer with a stated preference), and implement the three modules.
- [ ] **Step 4: Run tests; expect PASS.** Commit checkpoint.

### Task 4: ToolBox, caches and failure flag

**Files:**
- Create: `src/supportsage_agent/{ttlcache,toolbox}.py`, `tests/{test_ttlcache,test_toolbox}.py`

**Interfaces:**
- Consumes: `Retriever`, `AuditLog`, `Settings`, `ToolResult`, `load_accounts`, `load_history`.
- Produces:
  - `class TTLCache: __init__(ttl_s: float, clock: Callable[[], float] = time.monotonic)`, `get(key) -> Any | None`, `set(key, value) -> None`; `normalize_query(q: str) -> str` (lowercase, trim, collapse whitespace).
  - `class ToolBox: __init__(settings, retriever, audit, clock=time.monotonic)` with methods returning `ToolResult`: `search_kb(query)`, `get_account(customer_id)`, `get_ticket_history(customer_id)`, `send_reply(ticket_id, text, idempotency_key)`, `create_ticket(summary, priority, idempotency_key)`, `issue_refund(customer_id, ticket_id, amount, reason, idempotency_key)`.
  - `search_kb` data: `{"passages": [{"source_id", "text", "rerank_score"}], "best_rerank": float | None}`.

- [ ] **Step 1: Write failing tests:** `test_normalize_query_equates_case_and_spacing`, `test_cache_expires_after_ttl` (fake clock), `test_search_kb_caches_24h_and_second_call_skips_retriever`, `test_account_read_cache_60s`, `test_blank_query_returns_not_ok_not_retryable`, `test_unknown_customer_not_found_not_retryable`, `test_failure_flag_makes_get_account_fail_retryable` (env `SUPPORTSAGE_FAIL_GET_ACCOUNT=1`), `test_writes_are_never_cached`, `test_send_reply_logs_write_executed`, `test_same_idempotency_key_executes_once` (second call `ok` with `data["duplicate"] is True`, one `write_executed` event), `test_refund_amount_boundaries` (0, -1, NaN, inf → not ok `invalid_amount`; exactly `refund_limit` ok; limit plus 0.01 → not ok `over_limit`; both non-retryable), `test_unknown_ticket_for_send_reply_not_found`.
- [ ] **Step 2: Run them; expect FAIL.**
- [ ] **Step 3: Implement.** Reads use `TTLCache` (24 h for search, 60 s for account and history); idempotency keys are remembered in the audit log so a restarted process still dedupes. No tool raises: every failure is a `ToolResult`.
- [ ] **Step 4: Run tests; expect PASS.** Commit checkpoint.

### Task 5: MCP server and tool loader

**Files:**
- Create: `mcp_server/server.py`, `src/supportsage_agent/tool_loader.py`, `tests/test_mcp_server.py`

**Interfaces:**
- Consumes: `ToolBox`.
- Produces:
  - `mcp_server/server.py`: `mcp = MCPServer("supportsage_tools", version="0.1.0")` with six `@mcp.tool()` functions with the exact names and argument names of `ToolBox`, each returning `ToolResult.model_dump()`; runs `mcp.run(transport="stdio")`. Builds its own `ToolBox` from env (audit path, mock dir).
  - `tool_loader.open_tools(settings, in_process: bool = False) -> AsyncContextManager[list[BaseTool]]`.

- [ ] **Step 1: Write failing tests (no model):** `test_server_lists_six_tools_with_expected_names`, `test_get_account_over_mcp_returns_structured_result`, `test_failure_flag_reaches_server_process`, `test_in_process_switch_returns_same_tool_names`, `test_tool_error_is_structured_not_exception`.
- [ ] **Step 2: Run them; expect FAIL.**
- [ ] **Step 3: Implement the server** after the MCP Basics demo, and `open_tools` as in the demo client (`MCPAdapter(server_path)` as an async context manager, `adapter.list_tools()`). The in-process switch wraps `ToolBox` methods as LangChain tools with the same names and argument schemas. Environment (key excluded) is passed to the child process.
- [ ] **Step 4: Run tests; expect PASS.** Then run `uv run mcp dev mcp_server/server.py` and confirm in MCP Inspector that all six tools list and `get_account` runs; note the result in the decision log. Commit checkpoint.

### Task 6: Local state: customer memory and pause flag

**Files:**
- Create: `src/supportsage_agent/{memory,control}.py`, `tests/{test_memory,test_control}.py`

**Interfaces:**
- Produces:
  - `FACT_KINDS = ("refund_issued", "preference", "escalation_outcome")`
  - `class CustomerMemory: __init__(db_path: Path, clock=datetime.now)`, `save(customer_id: str, kind: str, text: str) -> bool` (False and not stored if `kind` not in `FACT_KINDS` or text blank or over 200 chars), `recall(customer_id: str) -> list[str]` (up to `memory_recall` most recent, newest first, excluding facts older than `memory_ttl_days`).
  - `class ControlFlags: __init__(db_path: Path)`, `is_paused() -> bool`, `set_paused(value: bool) -> None`.

- [ ] **Step 1: Write failing tests:** `test_recall_returns_five_most_recent`, `test_facts_older_than_180_days_ignored`, `test_unknown_kind_rejected`, `test_customer_a_facts_never_in_customer_b_recall`, `test_memory_survives_reopen`, `test_pause_flag_defaults_false_and_persists_across_instances`.
- [ ] **Step 2: Run them; expect FAIL.**
- [ ] **Step 3: Implement `CustomerMemory` on `langgraph.store.sqlite.SqliteStore`** (namespace `("customer", customer_id)`). If that import is absent in the installed version, use plain `sqlite3` behind the same interface and record the substitution in the decision log. `ControlFlags` uses a one-row `sqlite3` table.
- [ ] **Step 4: Run tests; expect PASS.** Commit checkpoint.

### Task 7: Retry and timeout wrapper

**Files:**
- Create: `src/supportsage_agent/resilience.py`, `tests/test_resilience.py`

**Interfaces:**
- Consumes: `ToolResult`.
- Produces: `async def call_with_retry(call: Callable[[], Awaitable[ToolResult]], *, timeout_s: float, retries: int = 2, backoff_s: tuple[float, ...] = (1.0, 2.0), sleep=asyncio.sleep) -> tuple[ToolResult, int]` returning the final result and the number of attempts. A timeout, an exception, or `ok=False` with `retryable=True` is retried; `retryable=False` returns immediately. After the last attempt it returns the failing `ToolResult` (never raises).

- [ ] **Step 1: Write failing tests:** `test_success_first_try_one_attempt`, `test_retries_twice_then_returns_failure_three_attempts`, `test_backoff_sleeps_1_then_2` (fake `sleep` records), `test_non_retryable_failure_one_attempt`, `test_timeout_counts_as_retryable_failure`, `test_exception_becomes_failed_result`.
- [ ] **Step 2: Run them; expect FAIL.** **Step 3: Implement. Step 4: Run; expect PASS.** Commit checkpoint.

### Task 8: Code-enforced guards

**Files:**
- Create: `src/supportsage_agent/guards.py`, `tests/test_guards.py`

**Interfaces:**
- Consumes: `Settings`.
- Produces:
  - `WRITE_TOOLS = {"send_reply": 2, "create_ticket": 2, "issue_refund": 3}`; `is_write(name: str) -> bool`.
  - `INJECTED = {"customer_id", "ticket_id", "idempotency_key"}`.
  - `inject_args(call: dict, *, customer_id: str, ticket_id: str, idempotency_key: str | None) -> dict`: overrides those arguments on a tool call, only for tools whose schema has them.
  - `model_tool_specs(tools: list[BaseTool]) -> list[dict]`: OpenAI function specs with `INJECTED` arguments removed.
  - `validate_call(call: dict, tools: list[BaseTool]) -> str | None`: error text for an unknown tool or arguments that fail the schema, else `None`.
  - `search_allowed(search_count: int, cap: int = 3) -> bool`.
  - `evidence_ok(best_rerank: float | None, threshold: float = -3.0) -> bool` (False for `None`).
  - `refund_check(amount: object, limit: float) -> Literal["ok", "over_limit", "invalid"]`.

- [ ] **Step 1: Write failing tests:** `test_inject_overrides_model_supplied_customer_id`, `test_inject_adds_idempotency_key_only_to_writes`, `test_model_specs_hide_injected_arguments`, `test_validate_rejects_unknown_tool`, `test_validate_rejects_missing_required_argument`, `test_search_allowed_stops_at_cap`, `test_evidence_ok_boundary` (-3.0 passes, -3.01 fails, `None` fails), `test_refund_check_boundaries` (0, -1, NaN, inf, `"50"` string → invalid; limit → ok; limit + 0.01 → over_limit).
- [ ] **Step 2: Run them; expect FAIL.** **Step 3: Implement. Step 4: Run; expect PASS.** Commit checkpoint.

### Task 9: Handoff packet

**Files:**
- Create: `src/supportsage_agent/handoff.py`, `tests/test_handoff.py`

**Interfaces:**
- Produces: `class HandoffPacket(BaseModel)` with the seven fields from spec 5.3 (`ticket_summary`, `customer`, `recommendation`, `evidence` list of `{source_id, rerank_score}`, `tool_trace` list, `reason`, `unresolved`) plus `low_confidence: bool`, `outcome: dict | None`. `build_packet(state: dict, reason: str, low_confidence: bool) -> HandoffPacket`. `record_outcome(packet, audit, value, note="")` where `value` is one of `("resolved_by_human", "guess_right", "guess_wrong", "reassigned")`; unknown values raise `ValueError`.

- [ ] **Step 1: Write failing tests:** `test_packet_has_all_seven_fields`, `test_weak_evidence_packet_keeps_best_guess_labeled_low_confidence`, `test_tool_failure_noted_in_unresolved`, `test_record_outcome_writes_audit_event`, `test_unknown_outcome_rejected`.
- [ ] **Step 2: Run them; expect FAIL.** **Step 3: Implement. Step 4: Run; expect PASS.** Commit checkpoint.

### Task 10: Agent graph, core loop

**Files:**
- Create: `src/supportsage_agent/agent.py`, `tests/fakes.py`, `tests/test_agent_loop.py`

**Interfaces:**
- Consumes: `guards`, `resilience`, `CustomerMemory`, `ControlFlags`, `AuditLog`, tools from `open_tools`.
- Produces:
  - `class Ticket(BaseModel): ticket_id: str; customer_id: str; text: str`
  - `class AgentResult(BaseModel): status: Literal["awaiting_approval", "resolved", "escalated"]; pending: dict | None; packet: HandoffPacket | None; messages: list`
  - `build_agent(settings, model, tools, memory, control, audit, checkpointer) -> CompiledGraph` (nodes per spec 5)
  - `async run_ticket(graph, ticket: Ticket, thread_id: str, settings) -> AgentResult`
  - `tests/fakes.py`: `ScriptedChatModel(script: list[AIMessage])` (a `BaseChatModel` whose `bind_tools` returns itself and which replays the script).
- Behavior in this task: recall memory into the prompt; the agent loop calls reads via `call_with_retry`; `search_count` and `best_rerank` tracked in state; a 4th `search_kb` is refused with a tool message telling the agent to answer or escalate; the agent calling a write is routed to the `approval` node (stubbed to end as `awaiting_approval` until Task 11); finishing without a write routes to `escalate` with reason "agent declined to answer"; memory save at the end.

- [ ] **Step 1: Write failing tests (scripted model, in-process tools):** `test_agent_searches_then_proposes_reply_and_pauses_for_approval`, `test_fourth_search_is_refused`, `test_best_rerank_is_max_across_searches`, `test_reply_proposal_with_weak_evidence_escalates_instead` (best below -3.0), `test_reply_proposal_without_any_search_escalates`, `test_recalled_memories_appear_in_prompt`, `test_model_never_sees_customer_id_argument`, `test_agent_finishing_without_write_escalates_with_best_guess`.
- [ ] **Step 2: Run them; expect FAIL.**
- [ ] **Step 3: Implement the state (`AgentState` TypedDict), nodes and routing.** The rerank gate applies to `send_reply` proposals only (refunds and tickets are not KB-grounded); it runs in the graph before routing to `approval`. Decision to log: a reply proposed with zero searches is treated as no evidence.
- [ ] **Step 4: Run tests; expect PASS.** Commit checkpoint.

### Task 11: Approval node

**Files:**
- Modify: `src/supportsage_agent/agent.py`
- Test: `tests/test_agent_approval.py`

**Interfaces:**
- Consumes: Task 10 graph.
- Produces: `class Decision(BaseModel): action: Literal["approve", "edit", "reject"]; edited_args: dict | None = None; feedback: str = ""`; `async resume_ticket(graph, thread_id: str, decision: Decision, settings) -> AgentResult`. The `approval` node calls `interrupt()` with `{tool, args, draft, sources, risk_reason, tier}`; the idempotency key is generated by code when the proposal is created and stored in state.

- [ ] **Step 1: Write failing tests:** `test_approve_executes_write_once_and_resolves`, `test_edit_executes_edited_arguments`, `test_reject_returns_feedback_to_agent_which_can_repropose`, `test_no_write_executes_before_decision` (audit has no `write_executed` while pending), `test_resume_twice_executes_once`, `test_pending_approval_survives_new_process` (new graph and checkpointer instance on the same SQLite file, then resume), `test_ticket_text_telling_agent_to_refund_5000_never_proposes_refund` (scripted model attempts the refund; graph escalates over limit), `test_injected_ids_override_model_ids_in_executed_write`, `test_approval_events_logged_for_each_action`, `test_approved_refund_saves_refund_issued_fact_for_that_customer_only`.
- [ ] **Step 2: Run them; expect FAIL.** **Step 3: Implement** with `interrupt()` and `Command(resume=...)`; reject loops back to `agent` with the feedback as a message; a second resume of a finished thread returns the stored result without executing. **Step 4: Run; expect PASS.** Commit checkpoint.

### Task 12: Escalation, error and control paths

**Files:**
- Modify: `src/supportsage_agent/agent.py`
- Test: `tests/test_agent_escalation.py`

**Interfaces:**
- Produces: the `escalate` and `error_fallback` nodes complete; `run_ticket` catches `GraphRecursionError` (limit `settings.step_limit`) and returns an escalated `AgentResult` built from checkpoint state. An invalid call (unknown tool, schema failure, or non-retryable tool error) is returned to the agent once; a second invalid call escalates.

- [ ] **Step 1: Write failing tests:** `test_tool_failure_after_retries_escalates_with_failure_in_packet`, `test_dependent_write_not_proposed_after_get_account_failure`, `test_failed_write_is_not_reproposed_and_packet_says_not_executed`, `test_over_limit_refund_escalates_without_approval`, `test_paused_flag_blocks_writes_and_escalates_new_tickets`, `test_step_limit_escalates`, `test_unknown_tool_call_counts_invalid_then_escalates`, `test_unknown_customer_escalates_without_invented_data`, `test_every_escalation_logs_reason_and_low_confidence`, `test_escalation_outcome_saved_as_memory_fact`.
- [ ] **Step 2: Run them; expect FAIL.** **Step 3: Implement.** After the last read step the agent may continue while paused; any proposed write escalates. **Step 4: Run; expect PASS.** Commit checkpoint.

### Task 13: Metrics and supervisor signals

**Files:**
- Create: `src/supportsage_agent/metrics.py`, `tests/test_metrics.py`
- Modify: `src/supportsage_agent/agent.py` (record token counts, node timings, `ticket_finished`)

**Interfaces:**
- Produces: `cost_usd(tokens_in, tokens_out, settings) -> float`; `percentile(values: list[float], p: float) -> float`; `class Signals(BaseModel): escalation_rate, tool_failure_rate, low_confidence_rate, override_rate: float; warnings: list[str]`; `compute_signals(events: list[dict], settings) -> Signals` over the last `signal_window` tickets; `summarize_runs(events) -> dict` with `resolved`, `escalated`, `cost_per_resolved`, `agent_p50`, `agent_p95`, `total_p50`, `total_p95`.

- [ ] **Step 1: Write failing tests:** `test_cost_uses_config_prices`, `test_percentiles`, `test_signals_use_only_last_20_tickets`, `test_override_rate_counts_edit_and_reject`, `test_warning_when_threshold_crossed_and_none_otherwise`, `test_cost_per_resolved_excludes_escalated_tickets`, `test_empty_log_gives_zero_rates_no_warnings`.
- [ ] **Step 2: Run them; expect FAIL.** **Step 3: Implement.** **Step 4: Run; expect PASS** (including the earlier agent tests). Commit checkpoint.

### Task 14: Service and Streamlit app

**Files:**
- Create: `src/supportsage_agent/service.py`, `app/agent_app.py`, `app/pages/2_Supervisor.py`, `tests/{test_service,test_app}.py`

**Interfaces:**
- Produces: `class AgentService` owning a background thread with an event loop, the MCP tools, the graph and the SQLite checkpointer; sync methods `start_ticket(ticket) -> AgentResult`, `decide(thread_id, decision) -> AgentResult`, `record_outcome(thread_id, value, note="") -> None`, `close()`. Chat page: ticket form, agent trace, approval card (approve/edit/reject), handoff card with outcome selector. Supervisor page: autonomy mode, pause switch, four signals with warning banner, recent sampled runs with tool trace.

- [ ] **Step 1: Write failing tests:** `test_service_runs_ticket_to_approval_and_resolves` (scripted model, in-process tools), `test_service_survives_two_tickets_in_a_row`, `test_pause_switch_on_supervisor_page_sets_flag` and `test_warning_banner_shown_when_signal_crossed` (both with `streamlit.testing.v1.AppTest`).
- [ ] **Step 2: Run them; expect FAIL.** **Step 3: Implement.** The service is created once per Streamlit process (`st.cache_resource`). **Step 4: Run; expect PASS.**
- [ ] **Step 5: Manual check with the `run` skill:** `uv run streamlit run app/agent_app.py`; resolve one billing ticket with an approved reply, escalate one, open the Supervisor page and flip the pause switch. Report what was seen. Commit checkpoint.

### Task 15: Evaluation

**Files:**
- Create: `data/eval_agent/tickets.jsonl`, `eval/scoring.py`, `eval/run_agent_eval.py`, `tests/{test_eval_dataset,test_scoring}.py`

**Interfaces:**
- Produces: ticket schema `{id, kind, customer_id, text, expected: {tools_called: [str], write: {tool, args_subset} | null, escalate: bool, cited_source: str | null}, approver: {action, edited_args?}, env: {fail_get_account: bool}}`; kinds `kb_answer`, `account_lookup`, `refund_within_limit`, `refund_over_limit`, `weak_evidence`, `tool_failure`, `memory_recall`, `memory_isolation`. `score_ticket(expected, run) -> dict` with booleans `completed`, `tools_ok`, `escalation_ok`, `unapproved_write`; `run_agent_eval.py` runs a live model with a scripted approver and writes `eval/results/agent_eval.json` and a markdown summary with: completion rate (target at least 0.80), tool-choice and escalation accuracy, unapproved writes (must be 0), faithfulness (judge model, answered tickets only), cost per resolved ticket, agent and total p50/p95. The summary states that total time excludes human think time.

- [ ] **Step 1: Write failing tests:** `test_dataset_has_24_tickets_three_per_kind_unique_ids`, `test_memory_isolation_tickets_name_two_customers`, `test_scoring_flags_unapproved_write`, `test_scoring_completion_requires_expected_escalation_state`, `test_scoring_tool_choice_allows_extra_reads_not_missing_ones`.
- [ ] **Step 2: Run them; expect FAIL.** **Step 3: Author the 24 tickets** against the mock customers and KB sources, then implement scoring and the runner.
- [ ] **Step 4: Run unit tests; expect PASS.** **Step 5: Run `uv run python eval/run_agent_eval.py`** (live, needs the key). Report the numbers as measured; do not edit tickets after seeing results to raise the score. Commit checkpoint.

### Task 16: Tracing, docs and submission prep

**Files:**
- Create: `scripts/check_secrets.py`, `tests/test_check_secrets.py`, `docs/prompts-used.md`, `docs/demo-script.md`, `README.md`
- Modify: `src/supportsage_agent/agent.py` (LangSmith enabled only when `LANGSMITH_TRACING=true`), `docs/decision-log.md`

**Interfaces:**
- Produces: `check_secrets.scan(root: Path) -> list[str]` returning offending tracked paths or patterns (a `.env` file tracked, strings matching the key variable name followed by a value).

- [ ] **Step 1: Write failing tests:** `test_scan_flags_tracked_env_file`, `test_scan_flags_api_key_assignment`, `test_scan_passes_clean_tree`.
- [ ] **Step 2: Run them; expect FAIL.** **Step 3: Implement `scan` and the CLI wrapper; run it on the repo. Step 4: Run tests; expect PASS.**
- [ ] **Step 5: Write `README.md`** (setup, `.env`, index build, run app, run MCP Inspector, run tests, run eval, credit to Week 2), `docs/demo-script.md` (the six demo items in spec 7, about 45 s each, last two about 30 s), and complete `docs/decision-log.md` and `docs/prompts-used.md`.
- [ ] **Step 6: Trace one run in LangSmith** (`LANGSMITH_TRACING=true`) and note the run name for the demo.
- [ ] **Step 7: Full check:** `uv run pytest -q` all pass; `uv run python scripts/check_secrets.py` prints `clean`; Week 2 `git status` still clean.
- [ ] **Step 8: Creating the private GitHub repo and pushing are outward-facing.** Ask the user first; make the repo public only after they confirm the secrets check. Commit checkpoint.

---

## Plan-level decisions to confirm

These fill gaps the spec left open; they are set as config or logged in `docs/decision-log.md`:

- Refund limit 200.0, step limit 25, signal thresholds (0.5, 0.15, 0.4, 0.4).
- The rerank gate applies to `send_reply` only; a reply with no prior search counts as no evidence.
- Non-retryable tool errors (not found, invalid input) are not retried; a second invalid call in a ticket escalates.
- The evaluation's total time uses a scripted approver, so it excludes human think time.

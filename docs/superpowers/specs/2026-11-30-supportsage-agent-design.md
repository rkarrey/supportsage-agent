# SupportSage Agent: Week 3 design

> Historical design/plan document: deviations made during the build (tracing skipped, additions such as approval_id, the plain-text nudge, the control database) are recorded in docs/decision-log.md.

Status: approved. Date: 2026-11-30. Location: `C:\Gen_Academy\Week_3\supportsage-agent` (its own Git repo, `main` branch). The Week 2 project stays untouched in `C:\Gen_Academy\Week_2\supportsage-rag` (`main`).

## 1. Intent and why

Week 3 of The Gen Academy asks for an agent, not a one-shot LLM call or a RAG lookup: it must decide its next step, call tools, keep state, recover from tool errors and hand off to a human. The project is an agentic extension of the author's Week 2 project, `supportsage-rag` (a hybrid-search support bot for the fictional product CloudDesk).

Today SupportSage is a fixed pipeline: retrieve, rerank, confidence gate, answer or escalate. It cannot look anything up beyond the knowledge base, cannot take an action, and its escalation is a bare message. The Week 3 work turns it into **one tool-calling support agent** that resolves a support ticket for a human support agent and asks that human before it changes anything.

One-liner (the handout's primer):

> My agent helps a CloudDesk support agent resolve customer tickets in a web UI, replacing the manual KB search and account lookup done today. It searches the KB, checks the account, and drafts the fix using 6 tools, hands off to a human before any reply is sent or refund issued and whenever its confidence is low, and I'll know it works when a ticket gets a usable resolution in under 2 minutes in at least 80 percent of the 24 test tickets.

Decided: the success bar is a usable resolution in under 2 minutes per ticket (total time including approval) for at least 80 percent of the 24 test tickets, which is 20 or more. This is a target, not a measured result.

## 2. Goals, non-goals, anti-goals

**Goals**
- A single LangGraph agent that loops over tools and decides when to stop.
- Agentic RAG: the agent chooses when to search the KB and can rephrase and re-search.
- Human-in-the-loop (HITL) approval before every write action, with approve / edit / reject.
- Escalation that produces a handoff packet a human can act on without redoing the work.
- State and memory: a checkpointer for pause/resume, and a local LangGraph store (SQLite-backed) for per-customer memory across sessions.
- Error handling: a failing tool is retried a bounded number of times, then the agent degrades to escalation.
- An MCP server that exposes the agent's tools, and an agent that consumes them from there.
- A human-on-the-loop (HOTL) supervisor panel with live signals and a pause switch.
- Light caching, plus cost-per-resolved-ticket and latency measurement.
- A task-completion evaluation, so claims about quality are measured (LangSmith tracing is skipped; see section 5.9).
- Nebius Token Factory for the chat model (required by the handout; already used in Week 2).
- The three submission deliverables: Google Doc, demo video (5 min or less), GitHub repo.

**Non-goals**
- Multiple agents, a router, a critic agent, Deep Agents, A2A. One agent is enough.
- Real side effects. Sending replies, creating tickets and refunds are mocked and write to a local audit log only.
- A voice interface.
- Real CRM or billing integration. Account data is a small synthetic file.
- Production auth, multi-tenancy, or hosting.

**Anti-goals** (failure even if it technically works)
- The agent takes a write action without an approval being recorded.
- The agent answers confidently from nothing: Week 2's behavior of escalating on weak evidence must not regress.
- A tool failure is swallowed and the agent invents the missing data.
- Customer memory from one customer appears in another's session.
- A demo that only works on the happy path.

## 3. Constraints

- Build on the existing code: `src/supportsage/` (retrieval, reranker, generation, config, evaluation), the Streamlit UI in `app/`, uv, Python 3.12, `.env` for provider settings.
- Week 2 stays reproducible and is never edited by Week 3 work: it lives in its own folder and repo (`supportsage-rag`, `main`). Week 3 lives in a separate folder and repo (`supportsage-agent`, `main`). The Week 3 repo copies the Week 2 modules and data it needs (retriever, reranker, embeddings, chunking, ingest, config, generation, the 40 KB documents) into its own package, so the GitHub submission is self-contained and does not depend on a sibling folder that reviewers will not have. The copied files are credited to Week 2 in the README.
- The Week 2 held-out evaluation split is already used and must not be reused for tuning; Week 3 needs a new test set.
- Calls go to Nebius through its OpenAI-compatible API; the key stays in `.env`, never committed, never printed.
- **Risk to verify first:** the chat model (`CHAT_MODEL`, Qwen3-30B-A3B-Instruct) must support reliable tool calling on Nebius. This is checked in the first spike, before anything else is built. The spike passes if the model picks the right tool with well-formed arguments in at least 9 of 10 scripted prompts across the six tools; this is a gate for continuing, not a quality claim. The models stay as in Week 2 (chat Qwen3-30B-A3B-Instruct, embeddings Qwen3-Embedding-8B, judge DeepSeek-V4.1-Flash). If the spike fails, another Nebius-hosted chat model is tried, chosen then from what Nebius lists, and set through `.env` only.
- Deadline: the handout lists Oct 25, 2026 (Builder of the Week) and Nov 11, 2026 (final certification deadline), both already past. Whether an extension applies is still to be confirmed with the course contact (the build went ahead without an answer; it is the author's open to-do). This stays marked as unconfirmed until there is an answer.
- Packages to add are limited to: a LangGraph SQLite checkpointer, `mcp[cli]` 2.3.0 (server and MCP Inspector), `langchain[mcp]` (client adapter, a beta API), and `langsmith` (already an optional extra). No other new frameworks.

## 4. Approaches considered

How to build the agent:

| Option | Shape | Trade-off |
|---|---|---|
| **A. Custom LangGraph `StateGraph` (chosen)** | Hand-wired agent node, tool node, approval node, escalate node and error node | Most control over control flow, interrupts and error paths; the control flow is visible in the code and the diagram, which suits the demo. More code. |
| B. `langchain.create_agent` + `HumanInTheLoopMiddleware` | The prebuilt loop with approval middleware | Fastest to build. Less visible control flow; a custom handoff packet, retry budget and pause switch are harder to express. |

**Chosen: A**, because the project's value is showing control flow, state and the human boundary, and it extends the existing `StateGraph` in `graph.py`.

Where the tools live:

| Option | Trade-off |
|---|---|
| In-process Python tools only | Simplest. Does not show MCP. |
| **MCP server consumed by the agent (chosen, because MCP is in scope)** | Tools run in a separate stdio process and can be tested with MCP Inspector. Adds a process boundary and a failure mode, which also serves the error-handling demo. |

## 5. Architecture

```
Streamlit UI (agent chat + approval cards + supervisor panel)
        |
LangGraph agent  ---- checkpointer (SQLite, thread_id = ticket)
   nodes: recall_memory -> agent <-> tools -> approval(interrupt) -> tools
          agent -> escalate (handoff packet) | answer | error_fallback -> escalate
        |                                  \
   MCP client (langchain.mcp MCPAdapter)    local memory store (namespace = customer)
        |
   MCP server (stdio): search_kb, get_account, get_ticket_history,
                       send_reply, create_ticket, issue_refund
        |
   Week 2 retriever (Chroma + BM25 + RRF + cross-encoder), mock account data, audit log
```

### 5.1 Tools and risk tiers (HITL handout tiers)

| Tool | Kind | Tier | Oversight |
|---|---|---|---|
| `search_kb(query)` | read | 0 | autonomous; wraps the Week 2 hybrid retriever and returns chunks with rerank scores |
| `get_account(customer_id)` | read | 0 | autonomous; reads `data/mock/accounts.json` |
| `get_ticket_history(customer_id)` | read | 0 | autonomous; reads mock ticket history |
| `send_reply(ticket_id, text)` | write | 2 | HITL: approve / edit / reject; mock send |
| `create_ticket(summary, priority)` | write | 2 | HITL; mock |
| `issue_refund(customer_id, ticket_id, amount, reason)` | write | 3 | HITL with one approver; an amount over the limit is never proposed for approval and the ticket is escalated with a handoff packet instead |

Tool conventions:
- **IDs come from the ticket, not the model.** The graph fills `customer_id` and `ticket_id` from the ticket being worked on, overriding any value the model supplies, so the agent cannot read or refund another customer's account.
- **`issue_refund` is tied to a ticket and a reason.** It takes `ticket_id` and `reason` as well as the amount, so the audit log records why it ran.
- **Idempotency keys are generated by code** for all three writes, never by the model.
- **Structured results.** Every tool returns a result with an `ok` flag and an `error` field. The graph treats `ok: false` as a failure for the retry rules in 5.5.
- **`create_ticket` differs from escalation.** Escalation hands the current ticket to a human with a handoff packet; `create_ticket` opens a separate follow-up ticket, after approval.

The agent proposes a write by calling the tool; the graph routes the call to an `approval` node that calls `interrupt()` with the proposed action, the draft, the cited sources and the risk reason. Nothing executes until the human responds.

### 5.2 Agent behavior

1. Recall memory (the 5 most recent saved facts for this customer from the local store, ignoring facts older than 180 days) and add it to the context.
2. The agent reasons and calls tools. Reads run directly. The agent may rephrase and search again, but is capped at 3 `search_kb` calls per ticket; after that it must answer or escalate.
3. For a write, the agent proposes; the human decides (approve, edit, reject with feedback). A rejection returns to the agent with the feedback.
4. Stop conditions: a resolution is approved and executed, or the agent escalates.
5. Escalate when: the best rerank score across all of the agent's searches for this ticket is below the Week 2 threshold (checked in code on the retrieved evidence, so the agent cannot skip it), the agent says it cannot answer from retrieved passages, a required tool is down after retries, the step limit is hit, or the pause switch is on.
6. On finish, save new short facts about the customer back to the local store. Only three kinds are saved: a refund issued (amount and date), a stated customer preference, and the reviewer's recorded outcome of an escalation. The agent writes each fact as one short line, and code rejects any fact that does not fit one of these kinds.

### 5.3 Handoff packet (from the HITL handout)

On escalation the agent produces a structured packet: ticket summary, customer, what the agent recommends, evidence (cited sources with scores), tool trace (calls and results), the risk trigger or reason for escalation, and what it could not resolve. When escalating on weak evidence, the packet still carries the agent's best guess, clearly labeled low confidence, so the human has a starting point. The UI shows it as a card; the same data is saved to the audit log. The reviewer then records an outcome on the card by choosing one value (resolved by human, agent's guess was right, agent's guess was wrong, or reassigned) with an optional one-line note, and that is also saved to the audit log. The card does not send anything to the customer.

### 5.4 State and memory

| Kind | Mechanism | Lifetime |
|---|---|---|
| Thread execution (pause/resume at an approval) | LangGraph SQLite checkpointer keyed by `thread_id` | Survives restarts |
| Customer memory | Local LangGraph store backed by SQLite, namespace `("customer", <customer_id>)`, 5 most recent facts recalled per ticket; facts older than 180 days (a config value) are ignored at recall | Across sessions, survives restarts |
| Artifacts | Audit log (JSONL) of every tool call, approval, reviewer action and final disposition | Durable |

Memory isolation is tested: customer A's memory must not appear in customer B's run. Memory is fully local: no external memory service and no extra account or key. Saved facts are short text written by the agent at the end of a ticket and limited to three kinds, so they hold no more customer detail than the ticket itself. Recall is by recency, not relevance.

### 5.5 Error handling

- Each tool call has a timeout and a bounded retry: 2 retries, with a 1 s then 2 s backoff. Timeouts are config values by tool class, starting at 10 s for reads and writes, 20 s for `search_kb` (Week 2's p95 latency was 10.8 s) and 60 s for the Nebius chat call.
- The mock `get_account` can be made to fail on demand (an environment flag) so the failure path can be demonstrated live. The demo also stops the MCP server process to show the same path when the process boundary breaks.
- After retries, the agent does not guess: the graph routes to `error_fallback`, which escalates with the failure noted in the handoff packet and disables write actions that depended on that tool. This one rule applies to reads and writes alike. If a write fails after retries it is not proposed again; the packet says the write was not executed.
- A `recursion_limit` caps agent steps; hitting it escalates.
- Duplicate protection: write tools carry an idempotency key per proposal so a resumed run cannot execute the same action twice.

### 5.6 HOTL supervisor panel

A second Streamlit page showing: current autonomy mode, a **pause switch** (when on, the agent finishes the current read step but proposes no writes, and new tickets are escalated), and live signals computed from the audit log over the last 20 tickets: escalation rate, tool failure rate, low-confidence rate, reviewer override rate, and recent sampled runs with their tool trace. Each signal has a threshold and shows a warning state with a visible banner when it is crossed; thresholds and the window size are config values. The panel only warns: it never pauses the agent by itself, and the supervisor decides whether to pause. The pause flag is stored in SQLite so the agent, which runs in a different process from the panel, checks it before each write.

### 5.7 MCP

One MCP server (`mcp` Python SDK, stdio transport) exposes all six tools, reads and writes together, as workflow-level tools, not raw API routes. The agent app starts the server itself as a child process and loads the tools through `langchain.mcp.MCPAdapter`, as in the Session 2 MCP Basics demo (server: `MCPServer` from `mcp` 2.3.0). The adapter is a beta API, so versions are pinned in the lockfile, and the first spike checks that its tools work inside the custom `StateGraph`. If that fails, `langchain-mcp-adapters` is the fallback; only the tool-loading code would change. The server validates inputs and writes the audit log; the approval gate stays in the graph. It is tested standalone with MCP Inspector and with a smoke test. Running the same tools in-process is kept as a development-only configuration switch for when the MCP path is being debugged; the submission demonstrates MCP.

### 5.8 Caching, cost, latency

- Week 2's embedding cache stays.
- A TTL cache for `search_kb` results keyed by normalized query (24 hours). Account and ticket reads use a short TTL (60 s). Nothing containing customer PII from memory or accounts goes into a shared cache.
- The caches are held in memory, since they are short-lived and cheap to rebuild.
- Per-run cost and latency are recorded (token counts from response metadata, timings per node) and reported as cost per resolved ticket and p50/p95 latency. Token prices are config values.
- A ticket counts as resolved when an approved write has executed, or an answer was delivered without escalation. Escalated tickets are counted separately, not as resolved.
- Latency is reported two ways: agent time only, and total time including human approval. The under 2 minute target is checked against the second.
- The numbers appear in the eval report, and the live ones also on the supervisor panel.

### 5.9 Evaluation and tracing

- A new test set of 24 tickets, written fresh (not reusing the Week 2 held-out split), three for each of eight kinds: answerable from the KB; needs an account lookup; refund within the limit; refund over the limit; weak evidence; a forced tool failure; a customer with saved memory; and two customers to check that memory does not leak. Each ticket has an expected outcome: which tools should be called, whether a write should be proposed and with what, whether it should escalate, and which KB source should be cited.
- Outcomes are scored by code (tool calls and final state). The judge model is used only for faithfulness of drafts to sources.
- The evaluation uses a scripted approver that approves, edits or rejects on cue per ticket, so it runs unattended and the no-unapproved-write check can be automated.
- Measures: task completion (reached the expected outcome), correct tool choice, correct escalation, no write executed without approval (must be 100 percent), faithfulness of drafts to sources, cost per resolved ticket, p50/p95 latency.
- Tracing through LangSmith is skipped for now (it is optional and needs an external account). The audit log and the supervisor page's recent runs with their tool traces show what the agent did, and the demo uses those instead.
- The 69 Week 2 tests keep passing; new modules get their own tests with scripted fake models, so most tests make no network calls.

## 6. Repository changes

A new project in `supportsage-agent/`: `src/supportsage_agent/` (agent graph, state, approval, handoff, memory, MCP client, audit log, signals, plus the retrieval modules copied from Week 2 under `retrieval/`), `mcp_server/` (the MCP server), `data/raw/` (the 40 CloudDesk KB documents, copied), `data/mock/` (accounts, ticket history), `data/eval_agent/` (new test set), `eval/`, `app/` (chat page and supervisor page), `tests/`, `pyproject.toml`, `README.md`, `.env.example`. The Week 2 folder is not modified.

## 7. Deliverables mapping

| Handout deliverable | Source |
|---|---|
| Project documentation (Google Doc) | Overview, data, prompts used while vibe coding, iterations, learnings; started from `docs/project-document.md` and the decision log |
| Demo video, 5 min or less | Scripted from the demo flow below |
| GitHub repo | This repo, with setup instructions in the README |

Working method: keep a running decision log and a prompts-used file in the repo while building, and assemble the Google Doc at the end from those files. The GitHub repo is created early as private and made public only for submission, after a check that no keys or secrets are in it; `.env` stays out of git. Commits are made only when asked.

Demo flow (target under 5 minutes, about 45 seconds per item, with the last two items shorter at about 30 seconds each): a billing ticket resolved with an approved reply; a refund approved by the reviewer, and an over-limit refund escalated instead; a low-confidence ticket escalated with a handoff packet; a forced tool failure that degrades to escalation; the supervisor panel with the pause switch; MCP Inspector showing the tools.

## 8. Mapping to the framework fields

| Field | Answer |
|---|---|
| Agent goal | Resolve a CloudDesk support ticket for a human support agent |
| Where used | Streamlit web app |
| Steps | Recall memory, search KB, look up account and history, draft resolution, request approval, execute, record outcome |
| Tools | 3 reads, 3 writes (section 5.1) |
| Remembers | Thread state (checkpointer) and per-customer facts (local store) |
| Never does | Send, refund or create anything without approval; issue a refund over the limit; guess when a tool is down; share one customer's data with another |
| Human-in-the-loop | Before every write (approve, edit or reject); an over-limit refund is escalated, not approved; review of every escalation |
| When something breaks | Retry twice, then escalate with the failure in the packet |
| How you know it worked | Task completion on the new test set; zero unapproved writes |

## 9. Details to settle during the build

Prompt wording for the agent; the exact store class; the exact mock data; the refund limit value; thresholds for the HOTL signals; the audit log format; the Streamlit layout; model parameters. Reasonable defaults are fine; record them in the decision log.

## 10. Risks

| Risk | Mitigation |
|---|---|
| The Nebius chat model is unreliable at tool calling | The first spike tests it; fallback is another Nebius-hosted model, set through `.env` |
| Recall by recency can miss an older but relevant fact, and the agent can write a wrong fact | Only three fact kinds, checked by code; 180-day expiry; test recall and customer isolation in the eval |
| Scope is large for one video | Core path first (agent, tools, HITL, handoff, errors, eval); MCP and the supervisor panel are built after the core works |
| Interrupt/resume bugs across process restarts | Checkpointer in SQLite; test resume after a restart |
| Deadline already past | Confirm an extension with the course contact |

## 11. Decisions

**Decided**
- The project extends SupportSage; it uses a single agent (no router or multiple agents).
- Success bar: a usable resolution in under 2 minutes per ticket for at least 80 percent of the 24 test tickets (20 or more).
- The agent loop as described in section 5.2 is the intended behavior.
- The agent may rephrase and re-search, capped at 3 searches per ticket.
- The escalation rule applies to the best rerank score across all of the agent's searches, checked in code.
- MCP and the HOTL supervisor panel are in scope.
- n8n is out of scope; the design does not follow any suggested sample project.
- Week 2 stays in its own folder and repo on `main`; Week 3 lives in a separate folder and repo on `main`, with no extra branches.
- Build approach A: a custom LangGraph `StateGraph`.
- Customer memory is local (a SQLite-backed LangGraph store), with no external memory service.
- Every write action needs human approval, with approve, edit or reject.
- Refunds use one approver, not two.
- A refund over the limit is escalated with a handoff packet, not sent for approval.
- The handoff packet has the seven fields in section 5.3.
- The packet includes the agent's best guess even when evidence is weak, labeled low confidence.
- After an escalation the reviewer records an outcome on the card, saved to the audit log.
- Both the SQLite checkpointer (pause and resume) and the per-customer memory are kept.
- Memory saves only three kinds of facts (a refund issued, a stated preference, an escalation outcome), each one short line checked by code.
- Memory recall returns the 5 most recent facts, not the most relevant.
- Facts older than 180 days are ignored at recall.
- A failing tool is retried twice (1 s then 2 s backoff), then the ticket is escalated with the failure in the packet. The same rule covers reads and writes, and dependent writes are blocked.
- The demo shows two failures: `get_account` failing on demand, and a stopped MCP server.
- Timeouts are set per tool class as config values: 10 s for reads and writes, 20 s for `search_kb`, 60 s for the Nebius chat call.
- MCP uses the stdio transport, not HTTP.
- The agent app starts the MCP server itself as a child process.
- One MCP server exposes all six tools.
- An in-process tool switch is kept as a development-only option; the submission demonstrates MCP.
- The supervisor panel shows the four signals (escalation, tool failure, low-confidence and reviewer override rates) plus recent sampled runs.
- Pause finishes the current read step, proposes no writes, and escalates new tickets. The flag is stored in SQLite and checked before each write.
- Signals are computed over the last 20 tickets.
- The panel shows warnings only; it does not pause the agent automatically.
- Three caches are kept: embeddings, `search_kb` results (24 hours) and account and ticket reads (60 seconds), all in memory. Writes are never cached.
- Resolved means an approved write executed or an answer delivered without escalation; latency is reported both as agent time and as total time including approval; cost and latency appear in the eval report and live on the panel.
- MCP follows the Session 2 MCP Basics demo: `MCPServer` from `mcp` 2.3.0 on the server and `langchain[mcp]` `MCPAdapter` on the client. `langchain-mcp-adapters` is the fallback if the first spike shows the adapter does not work inside the `StateGraph`.
- Non-goals stay as written (no multiple agents, no real side effects, no voice, no real CRM or billing, no production auth or hosting), and so do the five anti-goals, each tied to a check in the evaluation.
- The needed Week 2 modules and the 40 KB documents are copied into the Week 3 repo at `C:\Gen_Academy\Week_3\supportsage-agent` and credited to Week 2 in the README; Week 2 is not modified.
- The deadline extension is still to be confirmed with the course contact; this stays an open to-do for the author (see section 3) and is unconfirmed.
- The evaluation uses a new set of 24 tickets (three for each of eight kinds), scored by code, with the judge model only for faithfulness of drafts.
- The evaluation runs with a scripted approver. LangSmith tracing is skipped for now; the audit log and the supervisor page's recent runs stand in for it in the demo.
- The models stay as in Week 2. The first spike passes at 9 of 10 correct tool calls with well-formed arguments; if it fails, another Nebius model is tried through `.env`.
- The demo keeps all six items, each held to about 45 seconds (the last two about 30).
- A decision log and prompts-used file are kept in the repo as I build, and the Google Doc is assembled from them at the end.
- The GitHub repo is created early as private and made public only for submission, after a secrets check.
- The tool set is the six tools in section 5.1 (three reads, three writes).
- The graph fills `customer_id` and `ticket_id` from the ticket, so the model cannot choose them.
- `issue_refund` also takes `ticket_id` and `reason`, and idempotency keys for all writes are generated by code.
- Every tool returns a structured result with `ok` and `error` fields, and `ok: false` counts as a failure for the retry rules.

**Still open**
The deadline extension (section 3), which is the author's own to-do and unconfirmed. Details left for the build are in section 9.

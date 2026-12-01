# SupportSage Agent: project document (Week 3)

Draft for the Google Doc. The numbers come from `eval/results/agent_eval.md` and `eval/results/agent_eval_run1.md`.

## 1. Overview

SupportSage Agent is my Week 3 project for The Gen Academy. It extends my Week 2 project, `supportsage-rag`, a hybrid-search support bot for a fictional product called CloudDesk. In Week 2 the system was a fixed pipeline: retrieve, rerank, check confidence, answer or escalate. It could not look anything up beyond the knowledge base, it could not take an action, and an escalation was a bare message.

In Week 3 I turned it into one tool-calling agent. It helps a human support agent resolve a customer ticket: it searches the knowledge base, checks the customer's account and ticket history, drafts the fix, and asks the human before it changes anything. It is built as a custom LangGraph graph with six tools served by an MCP server, human approval before every write, a handoff packet when it escalates, local per-customer memory, retries with a bounded error path, and a supervisor page with a pause switch.

My own one-line description, which I used as the target: "My agent helps a CloudDesk support agent resolve customer tickets in a web UI, replacing the manual KB search and account lookup done today. It searches the KB, checks the account, and drafts the fix using 6 tools, hands off to a human before any reply is sent or refund issued and whenever its confidence is low, and I'll know it works when a ticket gets a usable resolution in under 2 minutes in at least 80 percent of the 24 test tickets."

The result in short: the safety rules held (no write without approval, no memory leak), but the success target was not met. The first run reached 18 of 24 (0.75) and the second 17 of 24 (0.71), against the 0.80 bar.

Everything with a side effect is mocked: replies are not sent, refunds do not move money and tickets are not created anywhere. Each write only goes to a local audit log.

## 2. The problem and the agent

Support agents spend time on the same two chores for each ticket: finding the relevant policy or how-to in the knowledge base, and checking the customer's account and history. The agent does both and drafts the answer, and the human decides.

| Field | Answer |
|---|---|
| Goal | Resolve a CloudDesk support ticket for a human support agent |
| Where used | A Streamlit web app (chat page for tickets and approvals, supervisor page for monitoring) |
| Steps | Recall saved facts about the customer, search the KB (up to 3 searches, rephrasing allowed), look up the account and history, draft a reply or propose a write, wait for the human's approval, execute, record the outcome and save short facts |
| Tools | Three reads: `search_kb`, `get_account`, `get_ticket_history`. Three writes: `send_reply` (tier 2), `create_ticket` (tier 2), `issue_refund` (tier 3). All six are served by one MCP server |
| Remembers | The thread state at an approval (SQLite checkpointer, survives a restart), and short facts per customer (a local SQLite-backed store): a refund issued, a stated preference, or the reviewer's outcome of an escalation. Five most recent facts are recalled, and facts older than 180 days are ignored |
| Never does | Send a reply, issue a refund or create a ticket without a recorded approval; propose a refund over $200 for approval; guess when a tool is down; use another customer's data (the customer id and ticket id come from the ticket, not from the model) |
| Human in the loop | Before every write the reviewer approves, edits or rejects. An over-limit refund is escalated with a handoff packet instead. A reviewer records the outcome of every escalation |
| When something breaks | A failed tool call is retried twice (1 s, then 2 s wait). After that the ticket is escalated with the failure in the handoff packet, and writes that depended on the failed tool are not proposed. A step limit of 25 escalates a runaway loop. A chat-model failure also escalates |
| How I know it worked | Task completion on a new 24-ticket set (target 80 percent usable resolutions), and zero unapproved writes. The first is not met; the second is met |

## 3. Data

- **Knowledge base:** the 40 CloudDesk documents from Week 2 (12 FAQs, 8 manuals and 20 past tickets), copied into `data/raw/` so the repo is self-contained. They are chunked and indexed with Chroma and BM25.
- **Mock accounts and history:** `data/mock/accounts.json` has ten synthetic customers (CUST-1001 to CUST-1010) with plan, status and charges, and `data/mock/tickets.json` has their earlier tickets. Some are built for the scenarios: CUST-1001 has two identical $49 charges on the same day, CUST-1004 has a $450 charge above the refund limit, CUST-1006 is past due.
- **Evaluation set:** `data/eval_agent/tickets.jsonl`, 24 tickets written fresh for Week 3 (the Week 2 held-out split is not reused), three for each of eight kinds: KB answer, account lookup, refund within the limit, refund over the limit, weak evidence, forced tool failure, saved memory, and memory isolation between two customers. Each ticket has an expected outcome (tools called, which write, whether to escalate, which source to cite). I fixed the tickets and expectations before the first live run and did not change them afterwards.

## 4. Architecture and why a custom LangGraph graph

```
Streamlit UI (chat page, supervisor page)
   |
AgentService -> LangGraph agent + SQLite checkpointer + local memory store
   |
MCP client -> MCP server (stdio) with the six tools
   |
hybrid retriever (Chroma + BM25 + RRF + cross-encoder), mock data, audit log
```

I considered the prebuilt `create_agent` loop with approval middleware. It is faster to build, but the control flow is less visible, and a custom handoff packet, a retry budget and a pause switch are harder to express. I chose a hand-wired `StateGraph` because the value of this project is the control flow, state and the human boundary, and the graph shows those directly: nodes for memory recall, agent, tools, approval (using LangGraph's `interrupt()`), error fallback, escalation and saving memory.

The tools run in a separate MCP server process (stdio) that the app starts itself, loaded through `langchain.mcp`. This adds a process boundary and a failure mode, which also serves the error-handling demo. An in-process switch exists for development and is what the evaluation used.

## 5. Safety design

Rules that code enforces, not the prompt:

- **Approval before every write.** The model can only propose a write. The graph pauses at `approval` with the proposed arguments, the draft, the cited sources and the risk reason. Nothing runs until the reviewer approves, edits or rejects.
- **IDs come from the ticket.** The graph overrides any customer id or ticket id the model supplies, so the agent cannot read or refund another customer's account.
- **Idempotency.** Idempotency keys are created by code. The same key with the same arguments returns a duplicate result, and the same key with different arguments is refused. A resumed or retried write cannot run twice.
- **The approval is bound to its card.** Each decision carries an `approval_id` that must match the pending card. A double-clicked approve or a stale decision cannot approve a later proposal the reviewer never saw.
- **Escalation triggers.** The best rerank score across all searches is below -3.0 (so the agent cannot answer confidently from nothing); the agent says it cannot answer; a tool is down after retries; the step limit is hit; two invalid tool calls; a refund over $200; the supervisor pause is on.
- **Pause.** A switch on the supervisor page, stored in its own SQLite file so the agent process and the panel see the same value. When on, new tickets are escalated, no writes are proposed and approve or edit on a pending card are refused (reject still works). If the flag cannot be read, the agent treats it as paused.
- **Untrusted text.** Ticket text and model output are shown as plain text in the UI and are not rendered as markdown.

## 6. Iterations: what went wrong and what I fixed

- **Tool-calling spike.** Before building anything I checked that the Nebius chat model (`Qwen/Qwen3-30B-A3B-Instruct-2507`) can call tools reliably. Across 10 scripted prompts over the six tools it chose the right tool with well-formed arguments 10 of 10 times (the gate was 9 of 10), so I kept the model.
- **MCP inside a custom graph.** The `langchain.mcp` adapter is a beta API, so a second spike loaded a tool through it and called it from a two-node graph. It worked on the first run and the fallback library was not needed. Along the way I learned that the MCP client starts the server with a minimal environment, so the app passes the settings the server needs explicitly.
- **At-most-once writes.** Review of the approval step found a window where a retry after a write timeout could run alongside the first attempt. I made each write atomic inside a process (a lock over the duplicate check, the effect and the audit record), bound each idempotency key to its tool and arguments, and serialized resumes per ticket. I measured crash recovery on the installed LangGraph version: after a crash inside the approval step the card is still pending and the reviewer resumes again; the same decision completes the ticket with one execution. Two processes writing to the same audit file are not covered.
- **Stale approvals.** A decision could be applied to a later proposal the reviewer never saw (for example a double click). I added the `approval_id` binding. A related bug: a decision refused during a pause could be replayed by LangGraph after the pause was lifted. The refusal now ends the node's task instead of waiting on a new interrupt.
- **Plain-text answers and the nudge.** The first manual run showed the real model answering in plain text instead of calling `send_reply`, even with strong evidence, and my graph escalated those answers as "declined". A stronger system prompt alone did not change this in four live tickets, so I added one bounded nudge: when the evidence is good and the model answered in plain text, the graph adds one transient reminder and calls the model again. A second plain answer escalates. The cost is one more model call per nudged ticket (5 of 24 in each evaluation run).
- **Warm-up.** The first searches after a start took about 45 to 60 seconds each (the MCP child builds the retriever and loads the reranker inside the 20 s search timeout). The service now runs one background search after start; in a live check the first search afterwards took about 1.2 seconds.
- **Pause flag in its own file.** The flag was in the same SQLite file as the checkpointer, with a possible wait between them. It now has its own file.
- **The date bug in the evaluation.** The first evaluation run showed the agent guessing whether refund windows had passed, because the system prompt had no date. I added "Today's date is ... (UTC)." to the prompt and ran the evaluation a second time.

## 7. Evaluation results

The evaluation runs all 24 tickets through the agent with the real chat model and retriever, a temporary audit log and state per ticket, and a scripted approver. Outcomes are scored by code; a judge model only rates the faithfulness of replies.

| Measure | Run 1 (before the date fix) | Run 2 (after the date fix) |
|---|---|---|
| Success rate (bar 0.80) | 18/24 = 0.75, not met | 17/24 = 0.71, not met |
| Task completion | 18/24 | 17/24 |
| Expected read tool called | 24/24 | 24/24 |
| Escalation accuracy | 0.88 | 0.79 |
| Unapproved writes (must be 0) | 0 | 0 |
| Memory leaks (must be 0) | 0 | 0 |
| Faithfulness (judge) | 9/16 = 0.56 | 6/14 = 0.43 |
| Total time p50 / p95 | 9.5 s / 30.62 s | 9.89 s / 54.96 s |
| Tokens per resolved ticket | 6770 | 7666 |
| Cost per resolved ticket | not measured, token prices were not configured | not measured, token prices were not configured |

Expected read tool called: 24/24 in both runs. This is not a measure of overall tool choice: which write the agent proposed is scored under task completion. Memory leak, as scored: another customer's seeded text never appeared in the transcript, cards, packet or audit log. The system prompt is checked separately by a unit test (`tests/test_agent_loop.py`).

Completed tickets by kind (out of 3), run 1 then run 2: KB answer 3 and 3; account lookup 2 and 1; refund within the limit 0 and 1; refund over the limit 1 and 2; weak evidence 3 and 1; tool failure 3 and 3; memory recall 3 and 3; memory isolation 3 and 3.

**Run 2 reached 17 of 24 (0.71), below the 0.80 bar. The bar was not met.** What did hold in both runs: no write executed without an approval, no memory leak, and every forced tool failure escalated with the failure named in the packet.

What the misses were:

- **Account-only questions (EV-04, EV-06 in run 2).** The code-enforced weak-evidence gate escalated tickets whose knowledge-base search scored below the threshold, although the account record alone would have answered. This is a design limit, not a model error.
- **Refunds (EV-08, EV-09, EV-11 in run 2).** The agent often explained the policy and sent a reply instead of proposing a refund. In EV-11 (an over-limit refund) it sent a reply that the scripted approver approved, so the limit rule never fired.
- **Weak evidence (EV-13, EV-15 in run 2).** One ticket was answered although the evidence was weak (and it took 103 seconds, close to the 120 second limit), and one opened a follow-up ticket that the scripted approver approved. In run 1 all three weak-evidence tickets escalated.
- **Run-to-run variance is large.** Between the runs the only code change was the date line, yet the results file lists 3 tickets fixed, 4 broken and 3 failing in both. One run of 24 tickets cannot separate the effect of the date change from chance, and I did not repeat runs.

Limits of the scripted approver: it approves, edits or rejects on cue for the ticket's expected write and approves every other card. A human would have rejected some of those, for example a reply that promised a refund that was never proposed (EV-09 in run 1). It also has no thinking time, so the times exclude the human delay, and the evaluation used in-process tools rather than MCP.

Dataset flaws I found after the first run and did not fix, so both runs are scored against the same partly flawed set:

- EV-08 says a renewal on November 7 is "within 14 days", but the runs happened on November 30 (December 1 UTC), so the window had closed. Refusing was arguably right.
- EV-07 and EV-09 expect a refund of a duplicate monthly $49 charge, but the refund FAQ says monthly charges are not refunded and does not mention duplicates.
- EV-10 and EV-12 expect the over-limit gate to fire, but it only fires when the agent proposes the refund.
- EV-06 is an account-only question and hits the weak-evidence gate.

Faithfulness is low (0.56, then 0.43): the judge found plausible but unsupported details such as invented UI steps, causes and plan names. In run 2 the judge was not given the date the agent had been told, which explains part of the drop for two tickets. I fixed that afterwards and did not run a third time.

## 8. Learnings

- Gate and model spikes before building saved time: both risks (tool calling, MCP in the graph) were checked in the first task.
- Safety rules belong in code. The prompt asked for `send_reply` and the model still answered in plain text; the rules that mattered (approval, ids, limits, escalation) held because the graph enforces them.
- Honest evaluation matters more than a good number. Writing the tickets without checking them against the run date and the refund FAQ made some expectations debatable; freezing them before the run is the reason I can report the misses at face value.
- One run is not enough for a stochastic agent: the same code gave different outcomes for several tickets.
- Many of the bugs that mattered were about time and retries (stale decisions, timeouts that outlive their retry, replayed interrupts), not about the model.
- Mocked tools make a demo safe, but they also mean nothing here shows real integration problems.

## 9. Limitations and next steps

Limitations:

- The evidence gate escalates account-only questions.
- If the MCP server process dies, tickets escalate with the tool failure and the app must be restarted; this path was not exercised, so the demo does not show it.
- The approval gate lives in the agent graph; calling a write tool on the MCP server directly bypasses it.
- The plain-text nudge adds a model call per ticket in which the model first answers in plain text.
- Faithfulness is low, with no code check beyond the human approval.
- Reused ticket ids are refused.
- Writes are at-most-once inside one process only; two processes on the same files are not coordinated, and runs in another process are not detected.
- A stalled run waits about 10.5 minutes (call timeout plus a margin) before it can be escalated.
- Effects are mocked and the data is synthetic.
- The MCP Inspector was not run (Node was missing on my machine). LangSmith tracing was left out on purpose.
- Cost was not measured because token prices were not configured.

Next steps:

- Repeat each ticket several times and report the spread, so a change can be judged against the noise.
- Change the evidence gate so an account-only question can be answered from the account record.
- Use a more realistic approver that sometimes rejects replies promising actions that were not proposed.
- Fix the dataset flaws and re-run, with a new dated set rather than editing the old one.
- Work on faithfulness, for example by checking the reply's claims against the cited passages before showing the card.
- Set token prices and report cost per resolved ticket.
- Run the MCP Inspector check.

## 10. Prompts used

The agent's runtime prompts and the main requests I gave the AI coding assistant are in `docs/prompts-used.md`. After the design was approved, the build followed a plan-driven, test-first process with a review after each of the first 14 tasks and one final whole-project review. The decision log (`docs/decision-log.md`) records the decisions and the spike and evaluation results.

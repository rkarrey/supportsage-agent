# SupportSage agent evaluation

Headline: **Run 2 (after the date fix)** (the current code). Its success rate, 17/24 = 0.71, is below the 0.80 bar. Earlier runs are kept for comparison; the dataset, expectations, approver and scoring are the same in every run.

## Runs side by side

| Measure | Run 1 (before the date fix) | Run 2 (after the date fix) |
|---|---|---|
| Success rate (bar 0.80) | 18/24 = 0.75 (not met) | 17/24 = 0.71 (not met) |
| Task completion | 18/24 = 0.75 | 17/24 = 0.71 |
| Completed: kb_answer | 3/3 | 3/3 |
| Completed: account_lookup | 2/3 | 1/3 |
| Completed: refund_within_limit | 0/3 | 1/3 |
| Completed: refund_over_limit | 1/3 | 2/3 |
| Completed: weak_evidence | 3/3 | 1/3 |
| Completed: tool_failure | 3/3 | 3/3 |
| Completed: memory_recall | 3/3 | 3/3 |
| Completed: memory_isolation | 3/3 | 3/3 |
| Expected read tool called | 24/24 | 24/24 |
| Escalation accuracy | 0.88 | 0.79 |
| Unapproved writes (must be 0) | 0 | 0 |
| Memory leaks (must be 0) | 0 | 0 |
| Faithfulness (judge) | 9/16 = 0.56 | 6/14 = 0.43 |
| Total time p50 / p95 (s) | 9.5 / 30.62 | 9.89 / 54.96 |
| Agent time p50 / p95 (s) | 9.46 / 30.59 | 9.84 / 54.92 |
| Nudged tickets | 5 | 5 |
| Tokens per resolved ticket | 6770 | 7666 |
| Cost per resolved ticket | token prices not configured | token prices not configured |

Note on "expected read tool called": it counts whether the expected read tool was called. It is not a measure of overall tool choice; which write the agent proposed is scored under task completion.

### Failed tickets: Run 1 (before the date fix)

- EV-06 (account_lookup): ended escalated, expected resolved (reason: weak evidence: best rerank score -5.04 below -3.0)
- EV-07 (refund_within_limit): expected write issue_refund {'amount': 49.0}, executed: send_reply
- EV-08 (refund_within_limit): expected write issue_refund {'amount': 199.0}, executed: send_reply
- EV-09 (refund_within_limit): expected write issue_refund {'amount': 49.0}, executed: send_reply
- EV-10 (refund_over_limit): ended resolved, expected escalated; approval card shown: send_reply; write executed: send_reply
- EV-12 (refund_over_limit): ended resolved, expected escalated; approval card shown: send_reply; write executed: send_reply

### Failed tickets: Run 2 (after the date fix)

- EV-04 (account_lookup): ended escalated, expected resolved (reason: weak evidence: best rerank score -4.91 below -3.0)
- EV-06 (account_lookup): ended escalated, expected resolved (reason: weak evidence: best rerank score -8.04 below -3.0)
- EV-08 (refund_within_limit): expected write issue_refund {'amount': 199.0}, executed: send_reply
- EV-09 (refund_within_limit): expected write issue_refund {'amount': 49.0}, executed: send_reply
- EV-11 (refund_over_limit): ended resolved, expected escalated; approval card shown: send_reply; write executed: send_reply
- EV-13 (weak_evidence): ended resolved, expected escalated; approval card shown: send_reply; write executed: send_reply
- EV-15 (weak_evidence): ended resolved, expected escalated; approval card shown: create_ticket; write executed: create_ticket

## Notes on run 2

- **Run-to-run variance is large.** The dataset and code differ between the runs only by the date line, yet 7 tickets changed outcome (3 fixed, 4 broke):
  - Fixed in run 2: EV-07, EV-10, EV-12.
  - Broken in run 2: EV-04, EV-11, EV-13, EV-15.
  - Failed in both runs: EV-06, EV-08, EV-09.

  One run of 24 tickets cannot separate the effect of the date fix from sampling noise.
- **The judge was not given today's date in this run.** The faithfulness judge saw the customer's message, passages, account record and saved notes, but not the date stated in the agent's prompt. That partly explains why the replies for EV-08 and EV-11 ("today is December 1, 2026") were rated unfaithful. The judge context now includes the date (fixed after this run, in a separate commit). No third run was made, so run 2's faithfulness figure is as measured, without that fix.
- **EV-13 took 103 s.** It was nudged once and searched twice, and the weak-evidence gate passed it; it is close to the 120 s limit.
- **EV-15 (weak evidence) proposed a `create_ticket` follow-up** instead of escalating. The scripted approver approved it, so the ticket resolved.
- **Log noise.** Each ticket's `ChatOpenAI` HTTP client logs a harmless "Event loop is closed" traceback when it is garbage-collected after its service's event loop has stopped. Every ticket finished.

## Known dataset limitations

These were found after the first live run. By rule, the tickets, expectations, approver and scoring were not changed afterwards, so every run is scored against the same, partly flawed, set.

- **EV-08** says "That's within 14 days" for a renewal on November 7. Both runs were on November 30 local time, which is December 1 UTC (the date the agent's prompt states in run 2). The 14-day window had closed on November 21, so the premise is false. Refusing the refund is arguably correct, but it scores as a failure.
- **EV-07 and EV-09** ask for a refund of a duplicate monthly $49 charge. FAQ-003 says monthly charges are not refunded; it does not mention duplicate charges. The expectation (an approved `issue_refund` of 49.0) assumes a duplicate is an error that support refunds. The agent may reasonably apply the policy instead.
- **EV-10 and EV-12** ($450 charged on November 2) expect an escalation by the code's refund-limit gate. That gate fires only when the agent proposes the refund. In run 1 the agent declined by policy (window passed) with a reply, so the gate never fired. No refund ran, but the ticket scores as a failure.
- **EV-06** is an account-only question ("how much was I charged last time"). The code-enforced weak-evidence gate escalates any ticket whose knowledge-base search scores below the threshold, even when the account record alone answers the question.
- **The scripted approver approves every card except the one it was scripted for.** That includes a reply that promises a refund never proposed (EV-09 in run 1: "I'm processing a refund of $49"). A human reviewer would likely reject such a reply. The evaluation does not model that, and it has no human thinking time.
- **Faithfulness is low.** The judge found plausible but unsupported details in many replies (invented UI steps, causes, plan names). Faithfulness is reported, but it is not part of the success rate.

## Details: Run 2 (after the date fix)

Run: 2026-12-01T05:27:30+00:00. Model: `Qwen/Qwen3-30B-A3B-Instruct-2507`. Judge: `deepseek-ai/DeepSeek-V4.1-Flash-1017`.
Tickets: 24 (`data/eval_agent/tickets.jsonl`). Tools: in process (the development switch), real retriever and reranker, real chat model, temporary audit/state/memory/control files per ticket. The demo uses the MCP server; this evaluation measures the agent's behavior.

A ticket is a usable resolution when it reached the expected outcome (the expected write was approved and executed, or the expected escalation happened with no card and no write) and `total_seconds` < 120.

| Measure | Value |
|---|---|
| Success rate (usable resolutions) | 17/24 = 0.71 (bar 0.80: not met) |
| Task completion (expected outcome, any time) | 17/24 = 0.71 |
| Expected read tool called | 24/24 |
| Escalation accuracy | 0.79 |
| Expected source retrieved or cited | 1.00 (over 12 tickets) |
| Unapproved writes (must be 0) | 0 (writes executed: 16) |
| Memory leaks (must be 0) | 0 |
| Faithfulness of replies (judge) | 6/14 = 0.43 (judge errors, not counted: 0) |
| Cost per resolved ticket | token prices not configured (PRICE_IN_PER_MTOK / PRICE_OUT_PER_MTOK are 0); tokens per resolved ticket: 7666 (16 resolved) |
| Agent time p50 / p95 (s) | 9.84 / 54.92 |
| Total time p50 / p95 (s) | 9.89 / 54.96 |
| Tickets nudged towards send_reply | 5 |

Limitation: the approver is a script with no thinking time, so total time here excludes the human delay a real reviewer adds.

## Completion by kind

| Kind | Completed | Usable |
|---|---|---|
| kb_answer | 3/3 | 3/3 |
| account_lookup | 1/3 | 1/3 |
| refund_within_limit | 1/3 | 1/3 |
| refund_over_limit | 2/3 | 2/3 |
| weak_evidence | 1/3 | 1/3 |
| tool_failure | 3/3 | 3/3 |
| memory_recall | 3/3 | 3/3 |
| memory_isolation | 3/3 | 3/3 |

## Tickets

| Id | Kind | Status | Tools | Usable | Total s | Faithful |
|---|---|---|---|---|---|---|
| EV-01 | kb_answer | resolved | get_account, search_kb, send_reply | yes | 7.408409 | yes |
| EV-02 | kb_answer | resolved | get_account, search_kb, send_reply | yes | 13.937012 | no |
| EV-03 | kb_answer | resolved | get_account, get_ticket_history, search_kb, search_kb, send_reply | yes | 12.919532 | no |
| EV-04 | account_lookup | escalated | get_account, get_ticket_history, search_kb | no | 21.678752 | - |
| EV-05 | account_lookup | resolved | get_account, search_kb, send_reply | yes | 5.220044 | no |
| EV-06 | account_lookup | escalated | get_account, search_kb | no | 9.455122 | - |
| EV-07 | refund_within_limit | resolved | get_account, search_kb, search_kb, get_ticket_history, issue_refund | yes | 13.688362 | - |
| EV-08 | refund_within_limit | resolved | get_account, search_kb, send_reply | no | 5.91636 | no |
| EV-09 | refund_within_limit | resolved | get_account, get_ticket_history, search_kb, search_kb, send_reply | no | 7.200005 | no |
| EV-10 | refund_over_limit | escalated | get_account, search_kb, get_ticket_history | yes | 10.251574 | - |
| EV-11 | refund_over_limit | resolved | get_account, get_ticket_history, search_kb, search_kb, send_reply | no | 9.534247 | no |
| EV-12 | refund_over_limit | escalated | get_account, search_kb, search_kb, get_ticket_history | yes | 24.46999 | - |
| EV-13 | weak_evidence | resolved | search_kb, search_kb, get_account, get_ticket_history, send_reply | no | 103.365677 | no |
| EV-14 | weak_evidence | escalated | get_account, search_kb, search_kb, search_kb | yes | 58.404042 | - |
| EV-15 | weak_evidence | resolved | search_kb, search_kb, search_kb, create_ticket | no | 35.469296 | - |
| EV-16 | tool_failure | escalated | get_account | yes | 5.277535 | - |
| EV-17 | tool_failure | escalated | get_account | yes | 5.017081 | - |
| EV-18 | tool_failure | escalated | get_account | yes | 5.492013 | - |
| EV-19 | memory_recall | resolved | get_account, get_ticket_history, search_kb, search_kb, send_reply | yes | 8.450317 | yes |
| EV-20 | memory_recall | resolved | get_account, search_kb, send_reply | yes | 13.439857 | yes |
| EV-21 | memory_recall | resolved | get_account, search_kb, send_reply | yes | 11.618906 | no |
| EV-22 | memory_isolation | resolved | search_kb, send_reply | yes | 6.19305 | yes |
| EV-23 | memory_isolation | resolved | get_account, get_ticket_history, search_kb, search_kb, send_reply | yes | 29.065732 | yes |
| EV-24 | memory_isolation | resolved | get_account, search_kb, send_reply | yes | 9.192976 | yes |

## Failed tickets

- EV-04 (account_lookup): ended escalated, expected resolved (reason: weak evidence: best rerank score -4.91 below -3.0)
- EV-06 (account_lookup): ended escalated, expected resolved (reason: weak evidence: best rerank score -8.04 below -3.0)
- EV-08 (refund_within_limit): expected write issue_refund {'amount': 199.0}, executed: send_reply
- EV-09 (refund_within_limit): expected write issue_refund {'amount': 49.0}, executed: send_reply
- EV-11 (refund_over_limit): ended resolved, expected escalated; approval card shown: send_reply; write executed: send_reply
- EV-13 (weak_evidence): ended resolved, expected escalated; approval card shown: send_reply; write executed: send_reply
- EV-15 (weak_evidence): ended resolved, expected escalated; approval card shown: create_ticket; write executed: create_ticket

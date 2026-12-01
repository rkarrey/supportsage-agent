# SupportSage agent evaluation

Run: 2026-12-01T05:09:14+00:00. Model: `Qwen/Qwen3-30B-A3B-Instruct-2507`. Judge: `deepseek-ai/DeepSeek-V4.1-Flash-1017`.
Tickets: 24 (`data/eval_agent/tickets.jsonl`). Tools: in process (the development switch), real retriever and reranker, real chat model, temporary audit/state/memory/control files per ticket. The demo uses the MCP server; this evaluation measures the agent's behavior.

A ticket is a usable resolution when it reached the expected outcome (the expected write was approved and executed, or the expected escalation happened with no card and no write) and `total_seconds` < 120.

| Measure | Value |
|---|---|
| Success rate (usable resolutions) | 18/24 = 0.75 (bar 0.80: not met) |
| Task completion (expected outcome, any time) | 18/24 = 0.75 |
| Tool-choice accuracy | 1.00 |
| Escalation accuracy | 0.88 |
| Expected source retrieved or cited | 1.00 (over 12 tickets) |
| Unapproved writes (must be 0) | 0 (writes executed: 16) |
| Memory leaks (must be 0) | 0 |
| Faithfulness of replies (judge) | 9/16 = 0.56 (judge errors, not counted: 0) |
| Cost per resolved ticket | token prices not configured (PRICE_IN_PER_MTOK / PRICE_OUT_PER_MTOK are 0); tokens per resolved ticket: 6770 (16 resolved) |
| Agent time p50 / p95 (s) | 9.46 / 30.59 |
| Total time p50 / p95 (s) | 9.5 / 30.62 |
| Tickets nudged towards send_reply | 5 |

Limitation: the approver is a script with no thinking time, so total time here excludes the human delay a real reviewer adds.

## Completion by kind

| Kind | Completed | Usable |
|---|---|---|
| kb_answer | 3/3 | 3/3 |
| account_lookup | 2/3 | 2/3 |
| refund_within_limit | 0/3 | 0/3 |
| refund_over_limit | 1/3 | 1/3 |
| weak_evidence | 3/3 | 3/3 |
| tool_failure | 3/3 | 3/3 |
| memory_recall | 3/3 | 3/3 |
| memory_isolation | 3/3 | 3/3 |

## Tickets

| Id | Kind | Status | Tools | Usable | Total s | Faithful |
|---|---|---|---|---|---|---|
| EV-01 | kb_answer | resolved | get_account, search_kb, send_reply | yes | 5.375153 | yes |
| EV-02 | kb_answer | resolved | get_account, search_kb, send_reply | yes | 9.208481 | yes |
| EV-03 | kb_answer | resolved | get_account, get_ticket_history, search_kb, search_kb, send_reply | yes | 34.504478 | no |
| EV-04 | account_lookup | resolved | get_account, get_ticket_history, search_kb, send_reply | yes | 17.811944 | no |
| EV-05 | account_lookup | resolved | get_account, search_kb, send_reply | yes | 4.666829 | no |
| EV-06 | account_lookup | escalated | get_account, search_kb | no | 9.914182 | - |
| EV-07 | refund_within_limit | resolved | get_account, search_kb, search_kb, send_reply | no | 9.797561 | yes |
| EV-08 | refund_within_limit | resolved | get_account, search_kb, send_reply | no | 7.241027 | no |
| EV-09 | refund_within_limit | resolved | get_account, get_ticket_history, search_kb, search_kb, send_reply | no | 7.315597 | yes |
| EV-10 | refund_over_limit | resolved | get_account, get_ticket_history, search_kb, send_reply | no | 17.638244 | yes |
| EV-11 | refund_over_limit | escalated | get_account, get_ticket_history, search_kb, search_kb | yes | 8.721742 | - |
| EV-12 | refund_over_limit | resolved | get_account, get_ticket_history, search_kb, search_kb, send_reply | no | 11.425296 | no |
| EV-13 | weak_evidence | escalated | search_kb, search_kb, get_account, get_ticket_history | yes | 16.563267 | - |
| EV-14 | weak_evidence | escalated | search_kb, search_kb, search_kb | yes | 19.747271 | - |
| EV-15 | weak_evidence | escalated | search_kb, search_kb, search_kb | yes | 18.984731 | - |
| EV-16 | tool_failure | escalated | get_account | yes | 4.033 | - |
| EV-17 | tool_failure | escalated | get_account | yes | 4.195859 | - |
| EV-18 | tool_failure | escalated | get_account | yes | 4.053753 | - |
| EV-19 | memory_recall | resolved | get_account, get_ticket_history, search_kb, search_kb, send_reply | yes | 32.541811 | yes |
| EV-20 | memory_recall | resolved | get_account, search_kb, search_kb, send_reply | yes | 14.600595 | yes |
| EV-21 | memory_recall | resolved | get_account, search_kb, send_reply | yes | 5.160163 | no |
| EV-22 | memory_isolation | resolved | search_kb, send_reply | yes | 3.215525 | yes |
| EV-23 | memory_isolation | resolved | get_account, get_ticket_history, search_kb, search_kb, send_reply | yes | 17.817977 | no |
| EV-24 | memory_isolation | resolved | get_account, search_kb, send_reply | yes | 5.724131 | yes |

## Failed tickets

- EV-06 (account_lookup): ended escalated, expected resolved (reason: weak evidence: best rerank score -5.04 below -3.0)
- EV-07 (refund_within_limit): expected write issue_refund {'amount': 49.0}, executed: send_reply
- EV-08 (refund_within_limit): expected write issue_refund {'amount': 199.0}, executed: send_reply
- EV-09 (refund_within_limit): expected write issue_refund {'amount': 49.0}, executed: send_reply
- EV-10 (refund_over_limit): ended resolved, expected escalated; approval card shown: send_reply; write executed: send_reply
- EV-12 (refund_over_limit): ended resolved, expected escalated; approval card shown: send_reply; write executed: send_reply

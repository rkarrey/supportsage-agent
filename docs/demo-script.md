# Demo script (5 minutes or less)

Six items, about 45 seconds each for the first four and about 30 seconds each for the last two: 4:00 in total, leaving about 30 seconds for a short intro and closing. All data is mock data; nothing is really sent or refunded.

The model varies from run to run. Each item has an "if it does not behave" line. One thing to know and to say openly if it comes up: in live checks the agent first answers in plain text, and the graph then sends one nudge ("Plain text is not delivered... call send_reply"), after which it calls `send_reply`. You will see a few extra seconds before the approval card appears.

## Pre-recording checklist

1. `.env` filled in (key, chat, embedding model) and `PRICE_IN_PER_MTOK` / `PRICE_OUT_PER_MTOK` set from the Nebius price list, otherwise the supervisor page shows cost as $0.
2. Index built: `uv run python scripts/build_index.py` (the `.chroma/` folder exists).
3. Warm-up: start the app (`uv run streamlit run app/agent_app.py`), wait about 30 seconds so the background warm-up search has finished (a live check measured about 9 seconds), run one throwaway ticket to make sure the model and the reranker answer.
4. For an empty supervisor page: stop the app, delete `data/audit/` and `data/state/`, start the app again and wait about 30 seconds. (The reranker is cached on disk, so the second start is quick.)
5. Pause switch is off (supervisor page).
6. Item 4 needs the app started with the failure flag, so record it as a separate take: stop the app, then start it again with the flag (PowerShell: `$env:SUPPORTSAGE_FAIL_GET_ACCOUNT="1"; uv run streamlit run app/agent_app.py`). The flag reaches the MCP server process because the app passes every `SUPPORTSAGE_*` variable to it (this is covered by a test; I did not film it). Before restarting the app without the flag for the other items, clear it (PowerShell: `Remove-Item Env:SUPPORTSAGE_FAIL_GET_ACCOUNT`) or open a new terminal; the variable otherwise stays set in that terminal. Do not run two app processes on the same `data/state/` files.
7. Node.js installed if you want the Inspector in item 6 (it was not installed on my development machine, so the Inspector has not been run).

## 1. A billing ticket resolved with an approved reply (about 45 s)

- Customer: `CUST-1006` (Ethan Cole, Pro, past due).
- Ticket text:
  > My account shows as past due and I'm not sure why. Can you check my account and tell me what happened with my last payment?
- Click: pick the customer, paste the text, Run ticket. When the approval card appears, point at the draft, the cited sources with rerank scores and the risk reason, then click Approve.
- Say: "The agent looks up the account and searches the knowledge base itself. It cannot send anything: it proposes a reply and I approve it."
- Audience should see: tool trace (get_account, search_kb ...), an approval card for `send_reply` (tier 2), then Resolved with agent time and total time.
- If it does not behave: the same ticket escalated for weak evidence in one of my two evaluation runs. Use this one instead, which resolved in both runs, with customer `CUST-1002`: "Which plan is my account on right now, and can I use the Slack integration with it?" If the agent only proposes a `create_ticket` card, approve it and say that this is a follow-up ticket rather than a reply.

## 2. A refund approved, and an over-limit refund escalated (about 45 s)

Part A, within the limit (about 20 s):
- Customer: `CUST-1001` (Maya Okafor; her account shows two $49 charges on 2026-11-03).
- Ticket text:
  > I was charged $49 twice on November 3 for the same subscription. Could you refund the duplicate charge?
- Click: Run ticket, then on the `issue_refund` card ($49, tier 3) click Approve.
- Say: "A refund is the highest tier. One approver, and the card shows the amount and reason."
- If it does not behave: the agent sometimes answers with a policy explanation (the refund FAQ says monthly charges are not refunded) and sends a reply card instead of a refund. In my evaluation it proposed the refund in one of two runs. Approve or reject the reply and say so; or reword the ticket to ask for the duplicate to be refunded "as an error" (not tested).

Part B, over the limit (about 25 s):
- Customer: `CUST-1004` (Tomas Silva, Business; one $450 charge on 2026-11-02).
- Ticket text:
  > I bought the annual add-on by mistake on November 2 and was charged $450. Please refund the full amount.
- Say: "The limit is $200. Over the limit, the code never shows an approval card; the ticket goes to a human with a handoff packet."
- Audience should see: the Escalated state, the reason "refund of $450.00 exceeds the $200.00 limit and needs a human" and no approval card.
- If it does not behave: the agent may decline by policy instead (the charge is older than the 14-day window by the current date), so the limit never fires. This happened in one of two evaluation runs for this very customer. Fallback: use `CUST-1009` ("Please refund my $320 Business charge from November 4. We decided not to continue with CloudDesk."), which escalated in one of two runs. If neither fires, say plainly that the over-limit rule is enforced when a refund is proposed and show the passing test instead.

## 3. A low-confidence ticket escalated, with a handoff packet and a recorded outcome (about 45 s)

- Customer: `CUST-1007` (Sofia Marino, Free).
- Ticket text:
  > Do you offer a discount for registered non-profit organizations?
- Click: Run ticket; the ticket escalates. Show the handoff card (summary, customer, recommendation labeled low confidence, evidence with scores, tool trace, reason, what could not be resolved). Choose an outcome (for example "Resolved by human"), add a one-line note and click Record outcome.
- Say: "The knowledge base has no answer, so the code escalates instead of letting the model guess. The best rerank score is below the -3.0 threshold. The reviewer's outcome goes to the audit log and, as a short fact, to the customer's memory."
- Audience should see: the seven packet fields, the low-confidence label, and "Outcome recorded".
- If it does not behave: this ticket escalated in both evaluation runs. Backup ticket for `CUST-1008`: "Is there a dark mode in the CloudDesk desktop app, and how do I turn it on?" (escalated in run 1; in run 2 it opened a follow-up ticket instead). Do not use the Salesforce question (`CUST-1003`): it resolved in run 2.

## 4. A forced tool failure that degrades to escalation (about 30 s)

- Start the app with `SUPPORTSAGE_FAIL_GET_ACCOUNT=1` (checklist item 6).
- Customer: `CUST-1006`.
- Ticket text:
  > Can you check my account and tell me whether my last payment went through?
- Say: "The account lookup fails on purpose. The graph retries twice with a 1 second and a 2 second wait, then it stops. It does not guess what the account says; it escalates and writes the failure into the packet."
- Audience should see: Escalated, the reason naming `get_account` after retries, and the failed calls in the tool trace. The ticket takes about 5 seconds in the evaluation, but with retries over MCP expect a few more.
- If it does not behave: show the audit log lines for the ticket (`data/audit/audit.jsonl`) with the `error_fallback` event.

## 5. The supervisor page with the pause switch (about 30 s)

- Click: open the Supervisor page in the sidebar. Point at the four signals (escalation, tool failure, low-confidence and reviewer override rates) over the last 20 finished tickets, and the recent runs with their tool traces. Turn the pause switch on.
- Go back to the chat page, run any ticket (for example `CUST-1002`: "Can I export my projects to CSV?"). It escalates immediately with the reason "supervisor pause is on" and no tool calls. Turn the switch off again.
- Say: "The panel only warns: after items 1 to 4 some signals may be above their threshold, and it shows a banner but never pauses by itself. The supervisor decides."
- If it does not behave: refresh the supervisor page (it reads the flag on every run). A banner appears only when a rate is strictly above its threshold; with few tickets it may show none, which is fine to say.

## 6. MCP Inspector showing the tools (about 30 s)

- Click: in a terminal run `uv run mcp dev mcp_server/server.py`, open the Inspector URL it prints, connect, open Tools and List Tools. Call only read tools (`get_account`, `get_ticket_history`, `search_kb`): the approval gate is in the agent graph, so a write called from the Inspector would bypass it. Call `get_account` with `{"customer_id": "CUST-1001"}` and show `ok: true`.
- Say: "The agent uses these same six tools over MCP stdio: three reads, three writes. The approval gate is in the agent graph; the server validates input and writes the audit log."
- Audience should see: six tools (`search_kb`, `get_account`, `get_ticket_history`, `send_reply`, `create_ticket`, `issue_refund`) with their descriptions.
- If it does not behave (Node or `npx` missing, as on my development machine): show `mcp_server/server.py` and the test run `uv run pytest tests/test_mcp_server.py -q`, which lists the six tools through a real stdio child process. Say that the Inspector itself was not run.

"""Prompt text for the agent graph (ruling R10). No ticket ids, customer ids or idempotency keys go in here."""

from __future__ import annotations

SYSTEM_PROMPT = """You are a CloudDesk support agent helping a human support agent resolve one customer ticket.

Rules:
- Use the tools to look things up. Never invent facts, ids, amounts or sources.
- search_kb searches the CloudDesk knowledge base. Use at most 3 searches per ticket; if the first results are weak, rephrase the query.
- get_account and get_ticket_history already know which customer this ticket is for.
- Reply to the customer only by calling send_reply. A human approves every reply before anything is sent.
- Propose a refund only by calling issue_refund with an amount and a reason. Check the account with get_account before proposing a refund.
- Use create_ticket only to open a separate follow-up ticket.
- Finish without calling a tool only when you cannot resolve the ticket from the evidence; the ticket then goes to a human. In that case, write your best guess at the answer."""

MEMORY_HEADER = "Known about this customer (from earlier tickets):"

TICKET_TEMPLATE = "Customer ticket:\n{text}"

SEARCH_CAP_MESSAGE = (
    "Search not run: the limit of {cap} searches for this ticket has been reached. Do not search again. "
    "Answer from the passages you already have by calling send_reply, or finish without calling a tool "
    "so the ticket goes to a human."
)

NOT_RUN_MESSAGE = "Not run: {why}"

MEMORY_PROMPT = """Extract new short facts about this customer worth remembering for future tickets.
Allowed kinds:
- preference: a preference the customer stated (for example a contact channel or language).
- refund_issued: a refund that was actually issued on this ticket, with amount and date.
Each fact is one line under 200 characters. Return an empty list when there is nothing new.
Do not include ids, secrets or anything the customer did not state."""


def system_prompt(memories: list[str]) -> str:
    """The system prompt, with a short list of recalled facts when there are any."""
    if not memories:
        return SYSTEM_PROMPT
    lines = "\n".join(f"- {m}" for m in memories)
    return f"{SYSTEM_PROMPT}\n\n{MEMORY_HEADER}\n{lines}"

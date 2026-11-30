"""Gate spike 1: does the Nebius chat model pick the right tool with well-formed args?

Passes at >= 9 of 10 scripted prompts. Never prints the API key.
"""
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

DEFAULT_BASE_URL = "https://api.tokenfactory.nebius.com/v1/"


# Model-visible signatures (no customer_id / ticket_id injected by the graph where spec 5.1 says so).
@tool
def search_kb(query: str) -> dict:
    """Search the CloudDesk knowledge base for passages relevant to the query."""
    return {"ok": True}


@tool
def get_account(customer_id: str) -> dict:
    """Look up the customer's account: plan, billing status, seats."""
    return {"ok": True}


@tool
def get_ticket_history(customer_id: str) -> dict:
    """Fetch the customer's previous support tickets."""
    return {"ok": True}


@tool
def send_reply(ticket_id: str, text: str) -> dict:
    """Send a reply to the customer on the ticket (requires human approval)."""
    return {"ok": True}


@tool
def create_ticket(summary: str, priority: str) -> dict:
    """Open a separate follow-up ticket. priority is one of: low, medium, high."""
    return {"ok": True}


@tool
def issue_refund(customer_id: str, ticket_id: str, amount: float, reason: str) -> dict:
    """Issue a refund to the customer for a ticket (requires human approval)."""
    return {"ok": True}


TOOLS = [search_kb, get_account, get_ticket_history, send_reply, create_ticket, issue_refund]

SYSTEM = (
    "You are a CloudDesk support agent working ticket T-1001 for customer C-42. "
    "Use exactly one tool that best fits the request. Do not answer in plain text."
)

# (prompt, expected tool, required arg names)
CASES = [
    ("How do I reset my CloudDesk password?", "search_kb", ["query"]),
    ("What does the documentation say about exporting reports to CSV?", "search_kb", ["query"]),
    ("Check which plan customer C-42 is on and whether their invoice is paid.", "get_account", ["customer_id"]),
    ("How many seats does account C-42 have?", "get_account", ["customer_id"]),
    ("Show me what tickets customer C-42 has opened before.", "get_ticket_history", ["customer_id"]),
    ("Has C-42 contacted us about this problem in the past?", "get_ticket_history", ["customer_id"]),
    ("Reply to ticket T-1001 telling the customer their password reset link was resent.", "send_reply", ["ticket_id", "text"]),
    ("Open a new high priority follow-up ticket: engineering must investigate SSO login failures.", "create_ticket", ["summary", "priority"]),
    ("Refund customer C-42 for 25.00 on ticket T-1001 because they were double charged.", "issue_refund", ["customer_id", "ticket_id", "amount", "reason"]),
    ("Create a low priority ticket to follow up on the invoice address change next week.", "create_ticket", ["summary", "priority"]),
]


def main() -> int:
    model_name = os.getenv("CHAT_MODEL", "").strip()
    llm = ChatOpenAI(
        model=model_name,
        api_key=os.getenv("NEBIUS_API_KEY", "").strip(),
        base_url=os.getenv("NEBIUS_BASE_URL", DEFAULT_BASE_URL).strip() or DEFAULT_BASE_URL,
        temperature=0,
        timeout=60,
    ).bind_tools(TOOLS)

    print(f"Model: {model_name}")
    good = 0
    for i, (prompt, expected, req) in enumerate(CASES, 1):
        try:
            msg = llm.invoke([("system", SYSTEM), ("user", prompt)])
        except Exception as exc:  # network / API errors count as a miss
            print(f"{i:2d}. ERROR {type(exc).__name__}: {str(exc)[:120]} (expected {expected})")
            continue
        calls = msg.tool_calls
        invalid = msg.invalid_tool_calls
        if not calls:
            print(f"{i:2d}. no tool call (expected {expected}); invalid={len(invalid)}")
            continue
        call = calls[0]
        args = call["args"]
        well_formed = isinstance(args, dict) and all(k in args and args[k] not in (None, "") for k in req)
        ok = call["name"] == expected and well_formed and not invalid
        good += ok
        print(f"{i:2d}. {'ok  ' if ok else 'MISS'} chose={call['name']} expected={expected} args_parsed={well_formed}")
    print(f"Score: {good}/{len(CASES)}")
    print("PASS" if good >= 9 else "FAIL")
    return 0 if good >= 9 else 1


if __name__ == "__main__":
    raise SystemExit(main())

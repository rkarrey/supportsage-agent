"""Tool descriptions shown to the model. Shared by the MCP server and the in-process tools so they never drift."""

TOOL_DOCS: dict[str, str] = {
    "search_kb": (
        "Search the support knowledge base and return the best matching passages, each with a source_id, its text "
        "and a rerank_score (higher means a better match), plus best_rerank, the highest score. Use this to find "
        "policy and how-to answers before replying to a customer. If the passages do not answer the question, "
        "rephrase the query with different keywords and search again. Searches are limited per ticket."
    ),
    "get_account": (
        "Look up the customer's account: name, plan, status and recent charges. Use this to check billing facts "
        "such as duplicate charges before proposing a refund or a reply. Returns ok=false with error 'not_found' "
        "if the customer does not exist."
    ),
    "get_ticket_history": (
        "Return the customer's past support tickets (earlier issues and how they were resolved). Use this to "
        "avoid repeating work and to see whether a problem has happened before."
    ),
    "send_reply": (
        "Propose a written reply to the customer on a ticket. The reply is not sent until a human approves it. "
        "Write the full, polite message in 'text' and cite the knowledge-base facts it relies on."
    ),
    "create_ticket": (
        "Propose opening a new follow-up ticket (separate from the current one). 'priority' must be one of "
        "'low', 'medium' or 'high'. It is not created until a human approves it."
    ),
    "issue_refund": (
        "Propose a refund of 'amount' to the customer for the given ticket, with a short 'reason' that is "
        "recorded in the audit log. Amounts above the refund limit are rejected. A human must approve the "
        "refund before any money moves."
    ),
}

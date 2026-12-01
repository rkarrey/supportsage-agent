"""SupportSage Agent chat page (Streamlit): ticket form, agent steps, approval card and handoff card.

    uv run streamlit run app/agent_app.py

The agent runtime (MCP tool server, checkpointer, graph) is one AgentService per process. The current ticket id is
kept in `st.session_state`; every rerun reloads its state from the checkpoint with `get_ticket`, so a browser
refresh or an app restart shows the same card again (the "Open tickets" list reopens it).
"""

import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import streamlit as st  # noqa: E402

import ui_helpers as ui  # noqa: E402
from supportsage_agent.agent import Decision  # noqa: E402
from supportsage_agent.handoff import OUTCOME_VALUES  # noqa: E402
from supportsage_agent.mockdata import load_accounts  # noqa: E402

PRIORITIES = ["low", "medium", "high"]
STATUS_MARK = {"ok": "ok", "error": "error", "proposed": "proposed"}

st.set_page_config(page_title="SupportSage Agent", layout="wide")
settings = ui.get_settings()
service = ui.get_service()
accounts = load_accounts(settings)


def customer_label(cid: str) -> str:
    acct = accounts.get(cid, {})
    return f"{cid} · {acct.get('name', 'unknown')} ({acct.get('plan', '?')})"


def open_ticket(ticket_id):
    st.session_state["ticket_id"] = ticket_id


# ---- sidebar ----
with st.sidebar:
    st.header("Customer")
    customer_id = st.selectbox("Customer", list(accounts), format_func=customer_label, key="customer")
    if service.is_paused():
        st.warning("Supervisor pause is ON: new tickets will be escalated")
    else:
        st.caption("Supervisor pause is off.")
    st.header("Open tickets")
    pending = service.list_pending()
    if not pending:
        st.caption("No tickets awaiting approval.")
    for item in pending:
        st.button(
            f"{item['ticket_id']} · {item['customer_id']} · {item['tool']} (tier {item['tier']})",
            key=f"open_{item['ticket_id']}", on_click=open_ticket, args=(item["ticket_id"],),
        )
    st.button("Clear view", on_click=open_ticket, args=(None,))

# ---- ticket form ----
st.title("SupportSage Agent")
with st.form("ticket_form"):
    st.caption(f"New ticket from {customer_label(customer_id)}")
    st.text_area("Ticket text", key="ticket_text", height=100)
    submitted = st.form_submit_button("Run ticket", type="primary")
if submitted:
    try:
        with st.spinner("The agent is working on the ticket..."):
            started = service.start_ticket(customer_id, st.session_state.get("ticket_text", ""))
        st.session_state["ticket_id"] = started.ticket_id
    except (ValueError, TimeoutError) as exc:
        st.error(str(exc))


# ---- run view ----
def render_steps(result) -> None:
    text = ui.ticket_text(result.messages)
    if text:
        st.markdown(f"**Ticket:** {text}")
    rows = ui.steps(result.messages)
    if rows:
        st.markdown("**Agent steps**")
        st.markdown("\n".join(
            f"{i}. `{r['name']}` {r['args']} · **{STATUS_MARK[r['status']]}**" + (f" ({r['detail']})" if r["detail"] else "")
            for i, r in enumerate(rows, 1)
        ))


def edit_fields(card: dict) -> dict:
    """Editable copies of the proposed arguments; returns the arguments as currently edited."""
    args, aid = dict(card["args"]), card["approval_id"]
    if card["tool"] == "send_reply":
        args["text"] = st.text_area("Reply text", value=str(args.get("text", "")), key=f"edit_text_{aid}", height=150)
    elif card["tool"] == "create_ticket":
        args["summary"] = st.text_input("Summary", value=str(args.get("summary", "")), key=f"edit_summary_{aid}")
        current = args.get("priority") if args.get("priority") in PRIORITIES else "medium"
        args["priority"] = st.selectbox("Priority", PRIORITIES, index=PRIORITIES.index(current), key=f"edit_priority_{aid}")
    elif card["tool"] == "issue_refund":
        amount = args.get("amount")
        start = float(amount) if isinstance(amount, (int, float)) and not isinstance(amount, bool) else 0.0
        args["amount"] = st.number_input("Amount (USD)", value=start, min_value=0.0, step=1.0, format="%.2f",
                                         key=f"edit_amount_{aid}")
        args["reason"] = st.text_input("Reason", value=str(args.get("reason", "")), key=f"edit_reason_{aid}")
    return args


def apply(ticket_id: str, decision: Decision) -> None:
    try:
        with st.spinner("Applying the decision..."):
            service.decide(ticket_id, decision)
    except (ValueError, TimeoutError) as exc:
        st.error(str(exc))  # for example the supervisor pause, or a stale card
        return
    st.rerun()


def render_card(ticket_id: str, card: dict) -> None:
    aid = card["approval_id"]
    with st.container(border=True):
        st.markdown(f"### Approval needed: `{card['tool']}`")
        st.markdown(f"**Risk tier {card['tier']}:** {card['risk_reason']}")
        if card.get("error"):
            st.warning(card["error"])
        st.markdown(f"**Draft:** {card['draft']}")
        st.markdown("**Cited sources**")
        for src in card.get("sources") or []:
            st.caption(f"{src.get('source_id')} · rerank {ui.score(src.get('rerank_score'))}")
        if not card.get("sources"):
            st.caption("No sources retrieved.")
        edited = edit_fields(card)
        feedback = st.text_input("Feedback (sent to the agent on Reject)", key=f"feedback_{aid}")
        c1, c2, c3 = st.columns(3)
        if c1.button("Approve", key=f"approve_{aid}", type="primary"):
            apply(ticket_id, Decision(approval_id=aid, action="approve"))
        if c2.button("Save edit and approve", key=f"edit_{aid}"):
            if edited == card["args"]:  # nothing changed: an approval, not an override
                apply(ticket_id, Decision(approval_id=aid, action="approve"))
            else:
                apply(ticket_id, Decision(approval_id=aid, action="edit", edited_args=edited))
        if c3.button("Reject", key=f"reject_{aid}"):
            apply(ticket_id, Decision(approval_id=aid, action="reject", feedback=feedback))


def render_resolved(ticket_id: str, result) -> None:
    info = service.run_info(ticket_id) or {}
    writes = info.get("writes") or []
    done = ", ".join(f"`{w['tool']}`" for w in writes) or "the agent's answer"
    st.success(f"Resolved: executed {done}.")
    for w in writes:
        st.caption(f"{w['tool']}: {ui.short_args(w.get('args'))}")
    answer = ui.final_answer(result.messages)
    if answer:
        st.markdown(f"**Agent's closing note:** {answer}")
    finish = info.get("finish")
    if finish:
        st.caption(f"Agent time {ui.seconds(finish.get('agent_seconds'))} · total time "
                   f"{ui.seconds(finish.get('total_seconds'))} · cost {ui.dollars(finish.get('cost_usd'))}")


def render_handoff(ticket_id: str, packet) -> None:
    with st.container(border=True):
        st.markdown("### Handed off to a human")
        if packet.low_confidence:
            st.warning("Low confidence: the recommendation is the agent's best guess on weak evidence.")
        customer = ", ".join(f"{k}: {v}" for k, v in packet.customer.items()) or "unknown"
        st.markdown(f"**Reason for escalation:** {packet.reason}")
        st.markdown(f"**Ticket summary:** {packet.ticket_summary}")
        st.markdown(f"**Customer:** {customer}")
        st.markdown(f"**Recommendation:** {packet.recommendation}")
        st.markdown("**Evidence**")
        for ev in packet.evidence:
            st.caption(f"{ev.get('source_id')} · rerank {ui.score(ev.get('rerank_score'))}")
        if not packet.evidence:
            st.caption("No evidence retrieved.")
        st.markdown("**Tool trace**")
        for call in packet.tool_trace:
            ok = "ok" if call.get("ok") else f"error: {ui.short(call.get('error'), 60)}"
            st.caption(f"{call.get('name')} {ui.short_args(call.get('args'))} · {ok}")
        if not packet.tool_trace:
            st.caption("No tool calls.")
        st.markdown("**Could not resolve**\n" + "\n".join(f"- {line}" for line in packet.unresolved))

        recorded = packet.outcome
        labels = [ui.OUTCOME_LABELS[v] for v in OUTCOME_VALUES]  # plain labels as options (AppTest-friendly)
        label = st.selectbox("Reviewer outcome", labels, key=f"outcome_{ticket_id}", disabled=bool(recorded))
        value = OUTCOME_VALUES[labels.index(label)]
        note = st.text_input("Note (optional)", key=f"outcome_note_{ticket_id}", max_chars=500, disabled=bool(recorded))
        if st.button("Record outcome", key=f"record_{ticket_id}", disabled=bool(recorded)):
            try:
                service.record_outcome(ticket_id, value, note)
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))
        if recorded:
            note_text = f" ({recorded.get('note')})" if recorded.get("note") else ""
            st.success(f"Outcome recorded: {ui.OUTCOME_LABELS.get(recorded.get('value'), recorded.get('value'))}{note_text}")


ticket_id = st.session_state.get("ticket_id")
if ticket_id:
    result = service.get_ticket(ticket_id)
    st.subheader(f"Ticket {ticket_id}")
    if result is None:
        st.info("This ticket has no saved state yet (unknown, or still running).")
    else:
        render_steps(result)
        if result.status == "awaiting_approval":
            render_card(ticket_id, result.pending)
        elif result.status == "resolved":
            render_resolved(ticket_id, result)
        elif result.packet is not None:
            render_handoff(ticket_id, result.packet)

"""The chat page's run view: agent steps, approval card, Resolved message and handoff card.

Untrusted text (customer ticket text, anything the model wrote, tool output, packet fields, notes) is shown with
`st.text`, or escaped with `ui.esc` when it sits inside markdown, so it can never render as a link, an image or a
heading. Markdown is used only for strings this page writes itself.
"""

from __future__ import annotations

import streamlit as st

import ui_helpers as ui
from supportsage_agent.agent import Decision
from supportsage_agent.handoff import OUTCOME_VALUES

PRIORITIES = ["low", "medium", "high"]
EDIT_KEYS = ("edit_text_{}", "edit_summary_{}", "edit_priority_{}", "edit_amount_{}", "edit_reason_{}")


def render_steps(result) -> None:
    text = ui.ticket_text(result.messages)
    if text:
        st.markdown("**Ticket**")
        st.text(text)
    rows = ui.steps(result.messages)
    if rows:
        st.markdown("**Agent steps**")
        st.text("\n".join(
            f"{i}. {r['name']} {r['args']} · {r['status']}" + (f" ({r['detail']})" if r["detail"] else "")
            for i, r in enumerate(rows, 1)
        ))


def reset_edits(aid: str) -> None:
    for pattern in EDIT_KEYS:
        st.session_state.pop(pattern.format(aid), None)


def edit_fields(card: dict) -> tuple[dict, str | None]:
    """Editable copies of the proposed arguments. Returns the arguments as currently edited, and a message when a
    field holds a value the tool cannot accept (an out-of-range priority, shown as invalid until replaced)."""
    args, aid = dict(card["args"]), card["approval_id"]
    problem = None
    if card["tool"] == "send_reply":
        args["text"] = st.text_area("Reply text", value=str(args.get("text", "")), key=f"edit_text_{aid}", height=150)
    elif card["tool"] == "create_ticket":
        args["summary"] = st.text_input("Summary", value=str(args.get("summary", "")), key=f"edit_summary_{aid}")
        proposed = args.get("priority")
        if proposed in PRIORITIES:
            args["priority"] = st.selectbox("Priority", PRIORITIES, index=PRIORITIES.index(proposed),
                                            key=f"edit_priority_{aid}")
        else:
            invalid = f"(invalid: {ui.short(proposed, 30)})"
            choice = st.selectbox("Priority", [invalid, *PRIORITIES], index=0, key=f"edit_priority_{aid}")
            if choice == invalid:
                problem = "The proposed priority is not valid. Pick low, medium or high, then Save edit and approve."
            else:
                args["priority"] = choice
    elif card["tool"] == "issue_refund":
        amount = args.get("amount")
        start = float(amount) if isinstance(amount, (int, float)) and not isinstance(amount, bool) else 0.0
        limit = float(ui.get_settings().refund_limit)  # the reviewer cannot edit a refund above the limit
        start = min(start, limit)
        args["amount"] = st.number_input("Amount (USD)", value=start, min_value=0.0, max_value=limit, step=1.0,
                                         format="%.2f",
                                         key=f"edit_amount_{aid}")
        args["reason"] = st.text_input("Reason", value=str(args.get("reason", "")), key=f"edit_reason_{aid}")
    return args, problem


def apply(service, ticket_id: str, decision: Decision) -> None:
    with st.spinner("Applying the decision..."):
        _, error = ui.safe_call(service.decide, ticket_id, decision)
    if error:
        st.error(ui.esc(error))  # for example the supervisor pause, or a stale card
        return
    st.rerun()


def render_card(service, ticket_id: str, card: dict) -> None:
    aid = card["approval_id"]
    with st.container(border=True):
        st.markdown(f"### Approval needed: {ui.esc(card['tool'])}")
        st.markdown(f"**Risk tier {ui.esc(card['tier'])}:** {ui.esc(card['risk_reason'])}")
        if card.get("error"):
            st.warning(ui.esc(card["error"]))
        st.markdown("**Draft**")
        st.text(str(card["draft"]))
        st.markdown("**Cited sources**")
        sources = card.get("sources") or []
        st.text("\n".join(f"{s.get('source_id')} · rerank {ui.score(s.get('rerank_score'))}" for s in sources)
                or "No sources retrieved.")
        edited, problem = edit_fields(card)
        dirty = edited != card["args"]
        if problem:
            st.warning(problem)
        if dirty:
            st.warning("Unsaved edits: use Save edit and approve, or Reset.")
            st.button("Reset", key=f"reset_{aid}", on_click=reset_edits, args=(aid,))
        feedback = st.text_input("Feedback (sent to the agent on Reject)", key=f"feedback_{aid}")
        c1, c2, c3 = st.columns(3)
        if c1.button("Approve", key=f"approve_{aid}", type="primary", disabled=dirty or bool(problem)):
            apply(service, ticket_id, Decision(approval_id=aid, action="approve"))
        if c2.button("Save edit and approve", key=f"edit_{aid}", disabled=bool(problem)):
            if not dirty:  # nothing changed: an approval, not an override
                apply(service, ticket_id, Decision(approval_id=aid, action="approve"))
            else:
                apply(service, ticket_id, Decision(approval_id=aid, action="edit", edited_args=edited))
        if c3.button("Reject", key=f"reject_{aid}"):
            apply(service, ticket_id, Decision(approval_id=aid, action="reject", feedback=feedback))


def render_resolved(service, ticket_id: str, result) -> None:
    info, error = ui.safe_call(service.run_info, ticket_id)
    info = info or {}
    writes = info.get("writes") or []
    done = ", ".join(ui.esc(w["tool"]) for w in writes) or "the agent's answer"
    st.success(f"Resolved: executed {done}.")
    if writes:
        st.text("\n".join(f"{w['tool']}: {ui.short_args(w.get('args'))}" for w in writes))
    answer = ui.final_answer(result.messages)
    if answer:
        st.markdown("**Agent's closing note**")
        st.text(answer)
    finish = info.get("finish")
    if finish:
        st.caption(f"Agent time {ui.seconds(finish.get('agent_seconds'))} · total time "
                   f"{ui.seconds(finish.get('total_seconds'))} · cost {ui.dollars(finish.get('cost_usd'))}")
    if error:
        st.caption(ui.esc(error))


def _section(title: str, text: str) -> None:
    st.markdown(f"**{title}**")
    st.text(text)


def render_handoff(service, ticket_id: str, packet) -> None:
    with st.container(border=True):
        st.markdown("### Handed off to a human")
        if packet.low_confidence:
            st.warning("Low confidence: the recommendation is the agent's best guess on weak evidence.")
        _section("Reason for escalation", packet.reason)
        _section("Ticket summary", packet.ticket_summary)
        _section("Customer", ", ".join(f"{k}: {v}" for k, v in packet.customer.items()) or "unknown")
        _section("Recommendation", packet.recommendation)
        _section("Evidence", "\n".join(f"{e.get('source_id')} · rerank {ui.score(e.get('rerank_score'))}"
                                       for e in packet.evidence) or "No evidence retrieved.")
        _section("Tool trace", "\n".join(
            f"{c.get('name')} {ui.short_args(c.get('args'))} · "
            + ("ok" if c.get("ok") else f"error: {ui.short(c.get('error'), 60)}")
            for c in packet.tool_trace) or "No tool calls.")
        _section("Could not resolve", "\n".join(f"- {line}" for line in packet.unresolved))

        recorded = packet.outcome
        labels = [ui.OUTCOME_LABELS[v] for v in OUTCOME_VALUES]  # plain labels as options (AppTest-friendly)
        label = st.selectbox("Reviewer outcome", labels, key=f"outcome_{ticket_id}", disabled=bool(recorded))
        value = OUTCOME_VALUES[labels.index(label)]
        note = st.text_input("Note (optional)", key=f"outcome_note_{ticket_id}", max_chars=500, disabled=bool(recorded))
        if st.button("Record outcome", key=f"record_{ticket_id}", disabled=bool(recorded)):
            _, error = ui.safe_call(service.record_outcome, ticket_id, value, note)
            if error:
                st.error(ui.esc(error))
            else:
                st.rerun()
        if recorded:
            st.success(f"Outcome recorded: {ui.esc(ui.OUTCOME_LABELS.get(recorded.get('value'), recorded.get('value')))}")
            if recorded.get("note"):
                st.text(f"Note: {recorded.get('note')}")


def render_ticket(service, ticket_id: str) -> None:
    st.subheader(f"Ticket {ui.esc(ticket_id)}")
    result, error = ui.safe_call(service.get_ticket, ticket_id)
    if error:
        st.error(ui.esc(error))
        return
    if result is None:
        st.info("No saved state for this ticket yet. If its run was interrupted, it is escalated to a human "
                "(interrupted run) when the app starts again; reopen it later from the sidebar.")
        return
    render_steps(result)
    if result.status == "awaiting_approval":
        render_card(service, ticket_id, result.pending)
    elif result.status == "resolved":
        render_resolved(service, ticket_id, result)
    elif result.packet is not None:
        render_handoff(service, ticket_id, result.packet)

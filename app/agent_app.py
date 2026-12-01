"""SupportSage Agent chat page (Streamlit): ticket form, agent steps, approval card and handoff card.

    uv run streamlit run app/agent_app.py

The agent runtime (MCP tool server, checkpointer, graph) is one AgentService per process. The page generates the
ticket id and stores it in `st.session_state` before the run starts, then reloads the ticket's state from its
checkpoint with `get_ticket` on every rerun. After a browser refresh (a new session) or an app restart, the sidebar
lists the tickets awaiting approval ("Open tickets") and the escalated tickets whose handoff card has no reviewer
outcome yet, so both cards can be reopened. The run view is in chat_views.py.
"""

import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import streamlit as st  # noqa: E402

import chat_views  # noqa: E402
import ui_helpers as ui  # noqa: E402
from supportsage_agent.mockdata import load_accounts  # noqa: E402

LIST_TIMEOUT_S = 5.0  # the sidebar lists are cheap; never let them hold the page

st.set_page_config(page_title="SupportSage Agent", layout="wide")
settings = ui.get_settings()
service = ui.get_service()
accounts = load_accounts(settings)


def customer_label(cid: str) -> str:
    acct = accounts.get(cid, {})
    return f"{cid} · {acct.get('name', 'unknown')} ({acct.get('plan', '?')})"


def open_ticket(ticket_id):
    st.session_state["ticket_id"] = ticket_id


def ticket_buttons(items: list[dict], prefix: str, describe) -> None:
    for item in items:
        st.button(ui.esc(f"{item['ticket_id']} · {item['customer_id']} · {describe(item)}"),
                  key=f"{prefix}_{item['ticket_id']}", on_click=open_ticket, args=(item["ticket_id"],))


# ---- sidebar ----
with st.sidebar:
    st.header("Customer")
    customer_id = st.selectbox("Customer", list(accounts), format_func=customer_label, key="customer")
    paused, flag_error = ui.read_pause(settings)
    if flag_error:
        st.error(flag_error)
    if paused:
        st.warning("Supervisor pause is ON: new tickets will be escalated")
    else:
        st.caption("Supervisor pause is off.")

    st.header("Open tickets")
    pending, error = ui.safe_call(service.list_pending, timeout=LIST_TIMEOUT_S)
    if error:
        st.error(ui.esc(error))
    elif not pending:
        st.caption("No tickets awaiting approval.")
    ticket_buttons(pending or [], "open", lambda i: f"{i['tool']} (tier {i['tier']})")

    st.header("Escalated, outcome not recorded")
    awaiting, error = ui.safe_call(service.list_awaiting_outcome, timeout=LIST_TIMEOUT_S)
    if error:
        st.error(ui.esc(error))
    elif not awaiting:
        st.caption("No handoff cards waiting for an outcome.")
    ticket_buttons(awaiting or [], "handoff", lambda i: ui.short(i["reason"], 40))
    st.button("Clear view", on_click=open_ticket, args=(None,))
    if st.button("Recover interrupted runs", help="Escalate runs that stopped without finishing (older than the "
                 "service's call timeout plus a margin) and record missing finish events."):
        count, error = ui.safe_call(service.reconcile_finishes)
        if error:
            st.error(ui.esc(error))
        else:
            st.caption(f"Recovered {count} ticket(s).")

# ---- ticket form ----
st.title("SupportSage Agent")
with st.form("ticket_form", clear_on_submit=True):  # a repeated submit carries no text, so it cannot run twice
    st.caption(f"New ticket from {ui.esc(customer_label(customer_id))}")
    text = st.text_area("Ticket text", key="ticket_text", height=100)
    submitted = st.form_submit_button("Run ticket", type="primary")
if submitted:
    if not text.strip():
        st.warning("Enter the ticket text first.")
    else:
        new_id = service.new_ticket_id()
        st.session_state["ticket_id"] = new_id  # stored before the run, so a lost rerun cannot lose the ticket
        with st.spinner("The agent is working on the ticket..."):
            _, error = ui.safe_call(service.start_ticket, customer_id, text, ticket_id=new_id)
        if error:
            st.error(ui.esc(error))

# ---- run view ----
current = st.session_state.get("ticket_id")
if current:
    chat_views.render_ticket(service, current)

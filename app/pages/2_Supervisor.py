"""Supervisor panel (spec 5.6): autonomy mode, the pause switch, the four signals with warning banners, run metrics
and recent runs with their tool trace.

It reads only the audit log and the pause flag (SQLite), so it works in any process and with an empty log. It only
warns: it never pauses the agent by itself.
"""

import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

import ui_helpers as ui  # noqa: E402
from supportsage_agent.audit import AuditLog  # noqa: E402
from supportsage_agent.control import ControlFlags  # noqa: E402
from supportsage_agent.metrics import compute_signals, recent_runs, summarize_runs  # noqa: E402

TARGET_S = 120.0  # spec 5.8: under 2 minutes, total time including human approval
SIGNALS = (
    ("Escalation rate", "escalation_rate", "warn_escalation"),
    ("Tool failure rate", "tool_failure_rate", "warn_tool_failure"),
    ("Low-confidence rate", "low_confidence_rate", "warn_low_confidence"),
    ("Reviewer override rate", "override_rate", "warn_override"),
)

st.set_page_config(page_title="SupportSage Supervisor", layout="wide")
settings = ui.get_settings()
flags = ControlFlags(settings.state_db)

st.title("Supervisor panel")
st.caption("Reads the audit log and the pause flag. The panel warns; it never pauses the agent by itself.")
st.button("Refresh")


def on_toggle() -> None:
    flags.set_paused(bool(st.session_state["pause_toggle"]))


# ---- autonomy mode and pause switch ----
try:
    paused = flags.is_paused()
except Exception as exc:  # noqa: BLE001 - the agent fails closed on an unreadable flag; say so here
    st.error(f"The pause flag cannot be read ({type(exc).__name__}); the agent treats this as paused.")
    paused = True
st.session_state["pause_toggle"] = paused  # always show the stored flag (another process may have changed it)
c1, c2 = st.columns([1, 2])
c1.metric("Autonomy mode", "Paused" if paused else "Running")
c2.toggle("Pause the agent", key="pause_toggle", on_change=on_toggle)
c2.caption("When on: new tickets are escalated, no writes are proposed, and approvals wait (reject still works). "
           "Takes effect immediately in every agent process.")

# ---- signals ----
try:
    events = AuditLog(settings.audit_path).read()
except ValueError as exc:
    st.error(ui.esc(exc))
    events = []
signals = compute_signals(events, settings)
st.subheader("Signals")
st.caption(f"Over the last {signals.tickets} finished tickets (window: {settings.signal_window}). "
           "A warning appears when a rate is above its threshold.")
for col, (label, key, threshold) in zip(st.columns(4), SIGNALS):
    col.metric(label, f"{getattr(signals, key):.0%}")
    col.caption(f"threshold {getattr(settings, threshold):.0%}")
for warning in signals.warnings:
    st.warning(warning)  # written by metrics.py from numbers only

# ---- run metrics ----
st.subheader("Runs")
summary = summarize_runs(events)
if summary["resolved"] + summary["escalated"] == 0:
    st.info("No finished tickets yet. Run a ticket on the chat page, then press Refresh.")
else:
    cols = st.columns(5)
    cols[0].metric("Resolved", str(summary["resolved"]))
    cols[1].metric("Escalated", str(summary["escalated"]))
    cols[2].metric("Cost per resolved", ui.dollars(summary["cost_per_resolved"]))
    cols[3].metric("Agent time p50 / p95", f"{summary['agent_p50']:.1f} / {summary['agent_p95']:.1f} s")
    cols[4].metric("Total time p50 / p95", f"{summary['total_p50']:.1f} / {summary['total_p95']:.1f} s")
    st.caption(f"Escalated tickets cost {ui.dollars(summary['escalated_cost_total'])} in total and are not counted "
               "as resolved. Total time includes the wait for human approval.")
    if summary["total_p95"] < TARGET_S:
        st.success(f"Total p95 {summary['total_p95']:.1f} s is under the 120 s target (2 minutes).")
    else:
        st.error(f"Total p95 {summary['total_p95']:.1f} s misses the 120 s target (2 minutes).")

    # ---- recent runs ----
    st.subheader("Recent runs")
    runs = recent_runs(events, limit=10)
    st.dataframe(
        pd.DataFrame([
            {"ticket": r["ticket_id"], "disposition": r["disposition"], "reason": r["reason"],
             "agent s": r["agent_seconds"], "total s": r["total_seconds"], "cost $": r["cost_usd"]}
            for r in runs
        ]),
        hide_index=True,
    )
    for r in runs:  # audit text is untrusted: escaped in labels, plain text in the body
        label = f"{r['ticket_id']} · {r['disposition']}" + (f" · {r['reason']}" if r["reason"] else "")
        with st.expander(ui.esc(label)):
            st.text("\n".join(
                f"{i}. {call['name']} · {'ok' if call['ok'] else 'failed'} · attempts {call['attempts']}"
                for i, call in enumerate(r["tool_trace"], 1)
            ) or "No tool calls.")

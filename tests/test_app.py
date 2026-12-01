"""The chat page (Task 14, ruling R17) with AppTest and a fake service injected through `ui_helpers.get_service`
(no graph, no model)."""

import inspect

import pytest

from supportsage_agent.agent import Decision
from supportsage_agent.control import control_flags
from supportsage_agent.service import AgentService, CallTimeout
from tests import app_support
from tests.app_support import CARD, FakeService, button, chat, submit, texts

settings = app_support.settings  # fixtures
fake = app_support.fake

PAGE_METHODS = ("new_ticket_id", "start_ticket", "decide", "get_ticket", "list_pending", "list_awaiting_outcome",
                "record_outcome", "run_info", "reconcile_finishes")


@pytest.mark.parametrize("name", PAGE_METHODS)
def test_fake_service_matches_the_real_service_signatures(name):
    real = list(inspect.signature(getattr(AgentService, name)).parameters)
    mock = list(inspect.signature(getattr(FakeService, name)).parameters)
    assert mock == real


def visible(at) -> str:
    """Everything the page renders as markdown-capable text, plus plain text blocks."""
    return " ".join(texts(at.markdown) + texts(at.caption) + texts(at.warning) + texts(at.text) + texts(at.success))


def test_form_submit_stores_the_page_id_and_shows_the_approval_card(fake):
    svc = fake()
    at = submit()
    assert svc.started == [("CUST-1001", "I was charged twice.", "TCK-FAKE0001")]
    assert at.session_state["ticket_id"] == "TCK-FAKE0001"
    assert at.text_area(key="edit_text_card-1").value == CARD["args"]["text"]
    assert {"Approve", "Save edit and approve", "Reject"} <= {b.label for b in at.button}
    page = visible(at)
    assert "billing-faq" in page and "2.50" in page and "Sends a message to the customer" in page


def test_blank_resubmission_does_not_start_another_ticket(fake):
    svc = fake()
    at = submit()
    button(at, "Run ticket").click().run()  # the form was cleared on submit
    assert len(svc.started) == 1
    assert any("Enter the ticket text" in t for t in texts(at.warning))


def test_approve_shows_the_resolved_message(fake):
    svc = fake()
    at = submit()
    button(at, "Approve").click().run()
    assert not at.exception
    assert svc.decisions == [("TCK-FAKE0001", Decision(approval_id="card-1", action="approve"))]
    assert any("Resolved" in t for t in texts(at.success))


def test_edits_disable_approve_until_saved_or_reset(fake):
    svc = fake()
    at = submit()
    at.text_area(key="edit_text_card-1").input("An edited reply.").run()
    assert button(at, "Approve").disabled
    assert any("Unsaved edits" in t for t in texts(at.warning))
    button(at, "Reset").click().run()
    assert at.text_area(key="edit_text_card-1").value == CARD["args"]["text"]
    assert not button(at, "Approve").disabled
    at.text_area(key="edit_text_card-1").input("An edited reply.").run()
    button(at, "Save edit and approve").click().run()
    assert svc.decisions == [("TCK-FAKE0001", Decision(approval_id="card-1", action="edit",
                                                        edited_args={"text": "An edited reply."}))]


def test_save_edit_with_unchanged_fields_is_an_approve(fake):
    svc = fake()
    at = submit()
    button(at, "Save edit and approve").click().run()
    assert svc.decisions[0][1] == Decision(approval_id="card-1", action="approve")


def test_reject_sends_the_feedback(fake):
    svc = fake()
    at = submit()
    at.text_input(key="feedback_card-1").input("Too vague")
    button(at, "Reject").click().run()
    assert svc.decisions[0][1] == Decision(approval_id="card-1", action="reject", feedback="Too vague")


def test_out_of_range_priority_is_shown_as_invalid_and_blocks_approve(fake):
    card = {**CARD, "tool": "create_ticket", "args": {"summary": "Follow up", "priority": "urgent"},
            "draft": "New ticket", "approval_id": "card-2"}
    svc = fake(card=card)
    at = submit()
    selector = at.selectbox(key="edit_priority_card-2")
    assert selector.value.startswith("(invalid")
    assert button(at, "Approve").disabled and button(at, "Save edit and approve").disabled
    selector.select("high").run()
    assert button(at, "Approve").disabled and not button(at, "Save edit and approve").disabled
    button(at, "Save edit and approve").click().run()
    assert svc.decisions[0][1].edited_args == {"summary": "Follow up", "priority": "high"}


def test_decide_error_is_shown_inline(fake):
    svc = fake(decide_error="invalid approval decision: the supervisor pause is on")
    at = submit()
    button(at, "Approve").click().run()
    assert not at.exception
    assert any("supervisor pause is on" in t for t in texts(at.error))
    assert svc.results["TCK-FAKE0001"].status == "awaiting_approval"


def test_untrusted_draft_is_never_rendered_as_markdown(fake):
    draft = "Hello ![x](http://evil/?q=1)\n### fake heading [link](http://evil/)"
    fake(card={**CARD, "draft": draft, "args": {"text": draft}})
    at = submit("### Customer heading ![y](http://evil/?leak=1)")
    rendered = texts(at.markdown) + texts(at.caption) + texts(at.warning) + texts(at.error) + texts(at.success)
    for source in rendered:
        assert "![" not in source and "](http" not in source and "### fake" not in source and "### Customer" not in source
    assert draft in texts(at.text)


def test_escalated_result_shows_the_handoff_card_and_records_an_outcome(fake):
    svc = fake(first="escalated")
    at = submit("Do you support SSO?")
    page = visible(at)
    for part in ("Question about SSO", "CUST-1002", "maybe enable SSO", "sso", "weak evidence", "No further detail"):
        assert part in page
    assert "Low confidence" in page
    selector = at.selectbox(key="outcome_TCK-FAKE0001")
    assert len(selector.options) == 4
    selector.select_index(1)
    at.text_input(key="outcome_note_TCK-FAKE0001").input("right call")
    button(at, "Record outcome").click().run()
    assert not at.exception
    assert svc.outcomes == [("TCK-FAKE0001", "guess_right", "right call")]
    assert button(at, "Record outcome").disabled


def test_reopen_from_open_tickets_and_from_the_awaiting_outcome_list(fake):
    svc = fake()
    svc.start_ticket("CUST-1001", "first", ticket_id="TCK-OLD1")
    svc.first = "escalated"
    svc.start_ticket("CUST-1002", "second", ticket_id="TCK-OLD2")
    at = chat()  # a new session (browser refresh): no ticket in view
    assert "ticket_id" not in at.session_state
    next(b for b in at.sidebar.button if "TCK" in b.label and "OLD1" in b.label).click().run()
    assert at.session_state["ticket_id"] == "TCK-OLD1"
    assert button(at, "Approve")
    next(b for b in at.sidebar.button if "OLD2" in b.label).click().run()
    assert at.session_state["ticket_id"] == "TCK-OLD2"
    assert button(at, "Record outcome")


def test_pause_indicator_reads_the_flag(fake, settings):
    fake()
    control_flags(settings).set_paused(True)
    at = chat()
    assert "Supervisor pause is ON: new tickets will be escalated" in texts(at.sidebar.warning)


def test_a_failing_service_call_shows_a_friendly_error(fake):
    fake(list_error=CallTimeout("the agent service call did not finish in 5 s"))
    at = chat()
    assert any("did not finish" in t for t in texts(at.sidebar.error))


def test_recover_interrupted_runs_button_calls_reconcile(fake):
    svc = fake()
    at = chat()
    next(b for b in at.sidebar.button if b.label == "Recover interrupted runs").click().run()
    assert svc.reconciled == 1
    assert any("Recovered 0 ticket(s)" in t for t in texts(at.sidebar.caption))


def test_refund_amount_input_is_capped_at_the_refund_limit(fake, settings):
    card = {**CARD, "tool": "issue_refund", "tier": 3, "args": {"amount": 49.0, "reason": "duplicate charge"}}
    fake(card=card)
    at = submit()
    amount = at.number_input(key="edit_amount_card-1")
    assert amount.max == settings.refund_limit and amount.value == 49.0

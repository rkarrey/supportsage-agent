"""Task 15 round 2: the system prompt states today's date (UTC), from an injectable source; nothing is stored."""

import asyncio
from datetime import date, datetime, timezone

from langchain_core.messages import SystemMessage

from supportsage_agent.agent_prompts import system_prompt
from tests.approval_harness import harness, reply, search
from tests.fakes import ai


def test_system_prompt_states_the_given_date_and_omits_it_when_none():
    assert "Today's date is 2026-11-30 (UTC)." in system_prompt([], today=date(2026, 11, 30))
    assert "Today's date is" not in system_prompt([])
    with_memory = system_prompt(["preference: email"], today=date(2026, 1, 2))
    assert "Today's date is 2026-01-02 (UTC)." in with_memory and "preference: email" in with_memory


async def _first_system_prompt(tmp_path, today):
    async with harness(tmp_path, [ai(search()), ai(reply())], build_kwargs={"today": today}) as h:
        await h.run()
        system = h.model.calls[0][0]
        state = await h.state()
    assert isinstance(system, SystemMessage)
    return system.content, state


def test_agent_prompt_contains_the_injected_date(tmp_path):
    content, state = asyncio.run(_first_system_prompt(tmp_path / "a", lambda: date(2026, 11, 30)))
    assert "Today's date is 2026-11-30 (UTC)." in content
    # never stored: not in the checkpointed messages or any state value
    assert "2026-11-30 (UTC)" not in repr(state)


def test_a_different_injected_date_changes_the_prompt(tmp_path):
    content, _ = asyncio.run(_first_system_prompt(tmp_path / "b", lambda: date(2027, 3, 4)))
    assert "Today's date is 2027-03-04 (UTC)." in content and "2026-11-30" not in content


def test_default_date_is_the_real_utc_date(tmp_path):
    async def go():
        async with harness(tmp_path, [ai(search()), ai(reply())]) as h:
            await h.run()
            return h.model.calls[0][0].content

    before = datetime.now(timezone.utc).date()
    content = asyncio.run(go())
    after = datetime.now(timezone.utc).date()
    assert f"Today's date is {before.isoformat()} (UTC)." in content or f"{after.isoformat()} (UTC)" in content

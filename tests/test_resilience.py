import asyncio

import pytest

from supportsage_agent.resilience import call_with_retry
from supportsage_agent.results import ToolResult

OK = ToolResult(ok=True, data={"x": 1})
FAIL = ToolResult(ok=False, error="boom", retryable=True)


class Recorder:
    def __init__(self):
        self.sleeps: list[float] = []

    async def __call__(self, s: float) -> None:
        self.sleeps.append(s)


def scripted(*outcomes):
    """A call() that yields each outcome in turn; exceptions are raised."""
    state = {"n": 0}

    async def call():
        i = min(state["n"], len(outcomes) - 1)
        state["n"] += 1
        o = outcomes[i]
        if isinstance(o, BaseException):
            raise o
        return o

    call.state = state
    return call


def run(call, **kw):
    kw.setdefault("timeout_s", 1.0)
    return asyncio.run(call_with_retry(call, **kw))


def test_success_first_try_one_attempt():
    rec = Recorder()
    result, attempts = run(scripted(OK), sleep=rec)
    assert result == OK and attempts == 1 and rec.sleeps == []


def test_retries_twice_then_returns_failure_three_attempts():
    call = scripted(FAIL)
    result, attempts = run(call, sleep=Recorder())
    assert result == FAIL and attempts == 3 and call.state["n"] == 3


def test_backoff_sleeps_1_then_2():
    rec = Recorder()
    run(scripted(FAIL), sleep=rec)
    assert rec.sleeps == [1.0, 2.0]


def test_non_retryable_failure_one_attempt():
    rec = Recorder()
    bad = ToolResult(ok=False, error="nope", retryable=False)
    result, attempts = run(scripted(bad), sleep=rec)
    assert result == bad and attempts == 1 and rec.sleeps == []


def test_timeout_counts_as_retryable_failure():
    async def slow():
        await asyncio.sleep(10)
        return OK

    rec = Recorder()
    result, attempts = run(slow, timeout_s=0.01, sleep=rec)
    assert result == ToolResult(ok=False, error="timeout", retryable=True)
    assert attempts == 3 and rec.sleeps == [1.0, 2.0]


def test_exception_becomes_failed_result():
    result, attempts = run(scripted(ValueError("bad thing")), sleep=Recorder())
    assert result == ToolResult(ok=False, error="ValueError: bad thing", retryable=True)
    assert attempts == 3


def test_success_on_second_attempt_one_sleep():
    rec = Recorder()
    result, attempts = run(scripted(FAIL, OK), sleep=rec)
    assert result == OK and attempts == 2 and rec.sleeps == [1.0]


def test_retries_zero_single_attempt_no_sleep():
    rec = Recorder()
    call = scripted(FAIL)
    result, attempts = run(call, retries=0, sleep=rec)
    assert result == FAIL and attempts == 1 and rec.sleeps == []


def test_negative_retries_treated_as_zero():
    call = scripted(FAIL)
    _, attempts = run(call, retries=-3, sleep=Recorder())
    assert attempts == 1


def test_fewer_backoff_values_reuses_last():
    rec = Recorder()
    _, attempts = run(scripted(FAIL), retries=4, backoff_s=(0.5,), sleep=rec)
    assert attempts == 5 and rec.sleeps == [0.5, 0.5, 0.5, 0.5]


def test_empty_backoff_means_no_sleeping():
    rec = Recorder()
    _, attempts = run(scripted(FAIL), backoff_s=(), sleep=rec)
    assert attempts == 3 and rec.sleeps == []


def test_cancellation_propagates():
    async def call():
        raise asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        run(call, sleep=Recorder())


def test_long_exception_message_truncated_to_200():
    result, _ = run(scripted(RuntimeError("x" * 500)), retries=0, sleep=Recorder())
    assert result.error == "RuntimeError: " + "x" * 200
    assert result.ok is False and result.retryable is True


@pytest.mark.parametrize("bad", [None, {"ok": True}, "text"])
def test_non_toolresult_return_is_non_retryable_failure(bad):
    rec = Recorder()
    result, attempts = run(scripted(bad), sleep=rec)
    assert result == ToolResult(ok=False, error=f"InvalidResult: {type(bad).__name__}", retryable=False)
    assert attempts == 1 and rec.sleeps == []


def test_retryable_failure_then_invalid_result_stops_at_two_attempts():
    rec = Recorder()
    result, attempts = run(scripted(FAIL, None), sleep=rec)
    assert result == ToolResult(ok=False, error="InvalidResult: NoneType", retryable=False)
    assert attempts == 2 and rec.sleeps == [1.0]

"""Retry and timeout wrapper for tool calls."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable

from supportsage_agent.results import ToolResult

_MAX_ERROR_CHARS = 200


async def call_with_retry(
    call: Callable[[], Awaitable[ToolResult]],
    *,
    timeout_s: float,
    retries: int = 2,
    backoff_s: tuple[float, ...] = (1.0, 2.0),
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> tuple[ToolResult, int]:
    """Run ``call`` with a per-attempt timeout, retrying retryable failures.

    Returns the final result and the number of attempts made. Never raises on
    tool failure; cancellation (CancelledError) propagates.
    """
    max_attempts = max(retries, 0) + 1
    result = ToolResult(ok=False, error="no attempt made", retryable=True)
    for attempt in range(max_attempts):
        try:
            result = await asyncio.wait_for(call(), timeout_s)
        except asyncio.TimeoutError:
            result = ToolResult(ok=False, error="timeout", retryable=True)
        except Exception as exc:  # CancelledError/KeyboardInterrupt are BaseException
            message = str(exc)[:_MAX_ERROR_CHARS]
            result = ToolResult(ok=False, error=f"{type(exc).__name__}: {message}", retryable=True)

        if not isinstance(result, ToolResult):
            result = ToolResult(ok=False, error=f"InvalidResult: {type(result).__name__}", retryable=False)

        if result.ok or not result.retryable:
            return result, attempt + 1
        if attempt < max_attempts - 1 and backoff_s:
            await sleep(backoff_s[min(attempt, len(backoff_s) - 1)])
    return result, max_attempts

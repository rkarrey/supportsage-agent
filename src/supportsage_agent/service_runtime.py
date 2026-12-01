"""The event-loop runtime under AgentService: one background thread running an asyncio loop, and a long-lived owner
task that opens the service's resources, waits for `close()`, and closes them again in the same task (the MCP
client's cancel scopes must be exited by the task that entered them).

Callers on any thread submit coroutines with `_call`, which waits with a bounded timeout. Background tasks started
with `_spawn` are tracked, cancelled and awaited by the owner task before the resources close.
"""

from __future__ import annotations

import asyncio
import atexit
import concurrent.futures
import functools
import logging
import threading
import weakref
from collections.abc import Awaitable, Callable, Coroutine
from contextlib import AsyncExitStack
from typing import Any, TypeVar

__all__ = ["CallTimeout", "LoopRuntime", "ServiceClosedError"]

_LOG = logging.getLogger(__name__)
T = TypeVar("T")


class ServiceClosedError(RuntimeError):
    """Raised by every call made after `close()`."""


class CallTimeout(TimeoutError):
    """A service call did not finish within its timeout (its coroutine was cancelled)."""


def _close_weak(ref: weakref.ref) -> None:
    runtime = ref()
    if runtime is not None:
        runtime.close()


class LoopRuntime:
    """Subclasses implement `_open(stack)` (enter resources on `stack`; runs in the owner task)."""

    call_timeout_s: float = 600.0
    close_timeout_s: float = 30.0

    def _start_runtime(self, start_timeout_s: float) -> None:
        self._lock = threading.Lock()  # guards _closed and _inflight
        self._closed = False
        self._inflight: set[concurrent.futures.Future] = set()
        self._background: set[asyncio.Task] = set()
        self._stop: asyncio.Event | None = None
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._run_loop, name="agent-service-loop", daemon=True)
        self._thread.start()
        ready: concurrent.futures.Future = concurrent.futures.Future()
        self._owner = asyncio.run_coroutine_threadsafe(self._own(ready), self._loop)
        self._atexit = functools.partial(_close_weak, weakref.ref(self))
        atexit.register(self._atexit)  # Streamlit never calls close(): stop the MCP child at interpreter exit
        try:
            ready.result(timeout=start_timeout_s)
        except BaseException:
            self.close()
            raise

    async def _open(self, stack: AsyncExitStack) -> None:  # pragma: no cover - abstract
        raise NotImplementedError

    def _run_loop(self) -> None:
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_forever()
        finally:
            pending = [t for t in asyncio.all_tasks(self._loop) if not t.done()]
            for task in pending:
                task.cancel()
            if pending:
                self._loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
            self._loop.run_until_complete(self._loop.shutdown_asyncgens())
            self._loop.run_until_complete(self._loop.shutdown_default_executor())
            self._loop.close()

    async def _own(self, ready: concurrent.futures.Future) -> None:
        """Open every resource, report ready, wait for close(), stop background tasks, then close the resources."""
        try:
            async with AsyncExitStack() as stack:
                await self._open(stack)
                self._stop = asyncio.Event()
                ready.set_result(None)
                self._after_ready()
                await self._stop.wait()
                await self._stop_background()
        except BaseException as exc:
            if not ready.done():
                ready.set_exception(exc)
                return
            raise

    def _after_ready(self) -> None:
        """Hook run on the loop right after the service is ready (for example to spawn a warm-up)."""

    def _spawn(self, coro: Coroutine[Any, Any, Any], name: str) -> asyncio.Task:
        """Start a tracked background task on the loop (call from the loop). Its exception is logged by type only."""
        task = self._loop.create_task(coro, name=name)
        self._background.add(task)

        def done(t: asyncio.Task) -> None:
            self._background.discard(t)
            if not t.cancelled() and t.exception() is not None:
                _LOG.warning("%s failed: %s", name, type(t.exception()).__name__)

        task.add_done_callback(done)
        return task

    async def _stop_background(self) -> None:
        tasks = list(self._background)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    def close(self) -> None:
        """Stop the loop thread and close the resources. Calls still running get `close_timeout_s` to finish and are
        then cancelled. Idempotent."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            inflight = list(self._inflight)
        atexit.unregister(self._atexit)
        if inflight:
            _, late = concurrent.futures.wait(inflight, timeout=self.close_timeout_s)
            for fut in late:
                fut.cancel()
        if self._stop is not None:
            self._loop.call_soon_threadsafe(self._stop.set)
        try:
            self._owner.result(timeout=self.close_timeout_s)
        except concurrent.futures.TimeoutError:
            self._owner.cancel()
            _LOG.warning("agent service resources did not close in %.0f s; cancelled", self.close_timeout_s)
        except BaseException as exc:  # noqa: BLE001 - a startup failure was already raised to the caller
            _LOG.debug("agent service owner ended with %s", type(exc).__name__)
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=self.close_timeout_s)

    def _call(self, factory: Callable[[], Awaitable[T]], timeout: float | None = None) -> T:
        """Run a coroutine on the loop and wait for it. On timeout it is cancelled and CallTimeout is raised."""
        limit = timeout or self.call_timeout_s
        with self._lock:
            if self._closed:
                raise ServiceClosedError("the agent service is closed")
            if threading.current_thread() is self._thread:
                raise RuntimeError("AgentService methods must not be called from its own loop thread")
            fut = asyncio.run_coroutine_threadsafe(factory(), self._loop)
            self._inflight.add(fut)
        try:
            return fut.result(timeout=limit)
        except concurrent.futures.TimeoutError:
            if fut.done():
                raise  # the coroutine itself raised a TimeoutError
            fut.cancel()
            raise CallTimeout(f"the agent service call did not finish in {limit:.0f} s") from None
        finally:
            with self._lock:
                self._inflight.discard(fut)

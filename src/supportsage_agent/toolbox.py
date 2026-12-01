"""The six agent tools. Every method returns a ToolResult and never raises.

Writes are at most once per idempotency key: each write holds an instance lock over validate, duplicate check,
execute and the `write_executed` append, and a key is bound to the tool and arguments it first ran with.
"""

from __future__ import annotations

import copy
import os
import threading
import time
import uuid
from typing import Any, Callable

from .audit import AuditLog
from .guards import refund_check
from .mockdata import load_accounts, load_history
from .results import ToolResult
from .ttlcache import TTLCache, normalize_query

PRIORITIES = {"low", "medium", "high"}


def _fail(error: str, retryable: bool = False) -> ToolResult:
    return ToolResult(ok=False, error=error, retryable=retryable)


def _blank(value: object) -> bool:
    return not isinstance(value, str) or not value.strip()


def _unexpected(exc: Exception) -> ToolResult:
    return _fail(str(exc) or type(exc).__name__, retryable=True)


class ToolBox:
    def __init__(self, settings, retriever, audit: AuditLog, clock: Callable[[], float] = time.monotonic):
        self.settings = settings
        self.retriever = retriever
        self.audit = audit
        self._kb_cache = TTLCache(settings.kb_cache_ttl_s, clock)
        self._read_cache = TTLCache(settings.read_cache_ttl_s, clock)
        # One write at a time per ToolBox: a retry after a timeout can arrive while the first attempt still runs
        # in another thread. In-process only; there is one execution path per deployment (no cross-process lock).
        self._write_lock = threading.Lock()

    # ---- reads ----
    def search_kb(self, query: str) -> ToolResult:
        try:
            if _blank(query):
                return _fail("blank_query")
            key = normalize_query(query)
            cached = self._kb_cache.get(key)
            if cached is not None:
                return ToolResult(ok=True, data=copy.deepcopy(cached))
            result = self.retriever.retrieve(query, mode="hybrid_rerank")
            passages = [
                {"source_id": c.source_id, "text": c.text, "rerank_score": c.rerank_score} for c in result.chunks
            ]
            scores = [p["rerank_score"] for p in passages if p["rerank_score"] is not None]
            data = {"passages": passages, "best_rerank": max(scores) if scores else None}
            self._kb_cache.set(key, data)
            return ToolResult(ok=True, data=copy.deepcopy(data))
        except Exception as exc:  # no tool ever raises
            return _unexpected(exc)

    def get_account(self, customer_id: str) -> ToolResult:
        try:
            if os.environ.get("SUPPORTSAGE_FAIL_GET_ACCOUNT") == "1":
                return _fail("simulated_failure", retryable=True)
            if _blank(customer_id):
                return _fail("not_found")
            key = ("account", customer_id)
            account = self._read_cache.get(key)
            if account is None:
                account = load_accounts(self.settings).get(customer_id)
                if account is None:
                    return _fail("not_found")
                self._read_cache.set(key, account)
            return ToolResult(ok=True, data=copy.deepcopy(account))
        except Exception as exc:
            return _unexpected(exc)

    def get_ticket_history(self, customer_id: str) -> ToolResult:
        try:
            if _blank(customer_id):
                return _fail("not_found")
            key = ("history", customer_id)
            history = self._read_cache.get(key)
            if history is None:
                if customer_id not in load_accounts(self.settings):
                    return _fail("not_found")
                history = load_history(self.settings).get(customer_id, [])
                self._read_cache.set(key, history)
            return ToolResult(ok=True, data=copy.deepcopy(history))
        except Exception as exc:
            return _unexpected(exc)

    # ---- writes (never cached) ----
    def send_reply(self, ticket_id: str, text: str, idempotency_key: str) -> ToolResult:
        try:
            with self._write_lock:
                if _blank(idempotency_key):
                    return _fail("invalid_input")
                if _blank(ticket_id) or not self._ticket_known(ticket_id):
                    return _fail("not_found")
                if _blank(text):
                    return _fail("invalid_input")
                return self._write("send_reply", ticket_id, {"ticket_id": ticket_id, "text": text}, idempotency_key)
        except Exception as exc:
            return _unexpected(exc)

    def create_ticket(self, summary: str, priority: str, idempotency_key: str) -> ToolResult:
        try:
            with self._write_lock:
                if _blank(idempotency_key) or _blank(summary) or not isinstance(priority, str) or priority not in PRIORITIES:
                    return _fail("invalid_input")
                new_id = f"NEW-{uuid.uuid4().hex[:8]}"
                return self._write(
                    "create_ticket", new_id, {"summary": summary, "priority": priority}, idempotency_key, returns_ticket=True
                )
        except Exception as exc:
            return _unexpected(exc)

    def issue_refund(
        self, customer_id: str, ticket_id: str, amount: Any, reason: str, idempotency_key: str
    ) -> ToolResult:
        try:
            with self._write_lock:
                if _blank(idempotency_key):
                    return _fail("invalid_input")
                if _blank(customer_id) or customer_id not in load_accounts(self.settings):
                    return _fail("not_found")
                if _blank(ticket_id) or not self._ticket_known(ticket_id):
                    return _fail("not_found")
                verdict = refund_check(amount, self.settings.refund_limit)
                if verdict == "invalid":
                    return _fail("invalid_amount")
                if verdict == "over_limit":
                    return _fail("over_limit")
                args = {"customer_id": customer_id, "ticket_id": ticket_id, "amount": amount, "reason": reason}
                return self._write("issue_refund", ticket_id, args, idempotency_key)
        except Exception as exc:
            return _unexpected(exc)

    # ---- helpers ----
    def _perform(self, tool: str, ticket_id: str, args: dict) -> None:
        """The side effect of a write, run between the duplicate check and the `write_executed` append.

        The writes are mocks, so this does nothing; tests override it to simulate a slow send."""

    def _ticket_known(self, ticket_id: str) -> bool:
        return any(e.get("type") == "ticket_started" and e.get("ticket_id") == ticket_id for e in self.audit.read())

    def _write(
        self, tool: str, ticket_id: str, args: dict, key: str, returns_ticket: bool = False
    ) -> ToolResult:
        """Execute once per key. Call with `_write_lock` held. A key already used for another tool or other
        arguments is a conflict: nothing runs, and the earlier write's arguments are never reported as this one's."""
        for e in self.audit.read():
            if e.get("type") == "write_executed" and e.get("idempotency_key") == key:
                if e.get("tool") != tool or e.get("args") != args:
                    return _fail("idempotency_key_conflict")
                data: dict[str, Any] = {"duplicate": True, "tool": tool}
                if returns_ticket:
                    data["ticket_id"] = e.get("ticket_id")
                return ToolResult(ok=True, data=data)
        self._perform(tool, ticket_id, args)
        self.audit.append("write_executed", ticket_id, tool=tool, args=args, idempotency_key=key)
        data = {"duplicate": False, "tool": tool}
        if returns_ticket:
            data["ticket_id"] = ticket_id
        return ToolResult(ok=True, data=data)

"""Local customer memory (spec 5.4): short facts in a LangGraph SqliteStore.

Namespace is ("customer", customer_id). Recall is by recency, not relevance. Facts older than
the TTL are ignored at recall. A connection is opened per call and closed before returning.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable
from uuid import uuid4

from langgraph.store.sqlite import SqliteStore

FACT_KINDS = ("refund_issued", "preference", "escalation_outcome")
MAX_FACT_CHARS = 200
_ALL = 100_000  # a customer holds a handful of short facts; read them all, then order in Python


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class CustomerMemory:
    def __init__(
        self,
        db_path: Path,
        clock: Callable[[], datetime] = _utc_now,
        recall_limit: int = 5,
        ttl_days: int = 180,
    ):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._clock = clock
        self._limit = recall_limit
        self._ttl = timedelta(days=ttl_days)

    def _items(self, store: SqliteStore, customer_id: str) -> list:
        ns = ("customer", customer_id)
        # Prefix search could also match longer namespaces; keep only this customer's exact one.
        return [i for i in store.search(ns, limit=_ALL) if tuple(i.namespace) == ns]

    def save(self, customer_id: str, kind: str, text: str) -> bool:
        if kind not in FACT_KINDS or not customer_id or not customer_id.strip():
            return False
        if not text or not text.strip() or len(text) > MAX_FACT_CHARS:
            return False
        with SqliteStore.from_conn_string(str(self.db_path)) as store:
            store.setup()
            seq = len(self._items(store, customer_id)) + 1
            store.put(
                ("customer", customer_id),
                uuid4().hex,
                {"kind": kind, "text": text, "created_at": self._clock().isoformat(), "seq": seq},
            )
        return True

    def recall(self, customer_id: str) -> list[str]:
        if not customer_id or not customer_id.strip():
            return []
        cutoff = self._clock() - self._ttl
        with SqliteStore.from_conn_string(str(self.db_path)) as store:
            store.setup()
            facts = [i.value for i in self._items(store, customer_id)]
        fresh = [f for f in facts if datetime.fromisoformat(f["created_at"]) >= cutoff]
        fresh.sort(key=lambda f: (datetime.fromisoformat(f["created_at"]), f["seq"]), reverse=True)
        return [f"{f['kind']}: {f['text']}" for f in fresh[: self._limit]]

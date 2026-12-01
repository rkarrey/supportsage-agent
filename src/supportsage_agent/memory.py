"""Local customer memory (spec 5.4): short facts in a LangGraph SqliteStore.

Namespace is ("customer", customer_id). Recall is by recency, not relevance. Facts older than
the TTL are ignored at recall. A connection is opened per call and closed before returning.
"""

from __future__ import annotations

import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable
from urllib.parse import quote
from uuid import uuid4

from langgraph.store.sqlite import SqliteStore

FACT_KINDS = ("refund_issued", "preference", "escalation_outcome")
MAX_FACT_CHARS = 200
# One store operation at a time in this process: the first setup() of a fresh db from two threads at once (two
# tickets' recall_memory nodes run in executor threads) races on its migrations table (IntegrityError).
_STORE_LOCK = threading.Lock()
_ALL = 100_000  # a customer holds a handful of short facts; read them all, then order in Python


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _namespace(customer_id: object) -> tuple[str, str] | None:
    """Namespace for a customer, or None when the id is not a usable non-blank string.

    The id is percent-encoded (so "%" itself becomes "%25") and "." is escaped too, because the
    store rejects periods, NUL bytes and empty labels in a label. The encoding is injective, so
    "a.b" and "a%2Eb" remain different customers.
    """
    if not isinstance(customer_id, str) or not customer_id.strip():
        return None
    label = quote(customer_id, safe="", errors="surrogatepass").replace(".", "%2E")
    return ("customer", label)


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

    def _items(self, store: SqliteStore, ns: tuple[str, str]) -> list:
        # Prefix search could also match longer namespaces; keep only this customer's exact one.
        return [i for i in store.search(ns, limit=_ALL) if tuple(i.namespace) == ns]

    def save(self, customer_id: str, kind: str, text: str) -> bool:
        ns = _namespace(customer_id)
        if ns is None or kind not in FACT_KINDS:
            return False
        if not text or not text.strip() or len(text) > MAX_FACT_CHARS:
            return False
        with _STORE_LOCK, SqliteStore.from_conn_string(str(self.db_path)) as store:
            store.setup()
            seq = len(self._items(store, ns)) + 1
            store.put(
                ns,
                uuid4().hex,
                {"kind": kind, "text": text, "created_at": self._clock().isoformat(), "seq": seq},
            )
        return True

    def recall(self, customer_id: str) -> list[str]:
        ns = _namespace(customer_id)
        if ns is None:
            return []
        cutoff = self._clock() - self._ttl
        with _STORE_LOCK, SqliteStore.from_conn_string(str(self.db_path)) as store:
            store.setup()
            facts = [i.value for i in self._items(store, ns)]
        fresh = [f for f in facts if datetime.fromisoformat(f["created_at"]) >= cutoff]
        fresh.sort(key=lambda f: (datetime.fromisoformat(f["created_at"]), f["seq"]), reverse=True)
        return [f"{f['kind']}: {f['text']}" for f in fresh[: self._limit]]

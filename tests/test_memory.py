from datetime import datetime, timedelta, timezone

import pytest

from supportsage_agent.memory import FACT_KINDS, CustomerMemory

T0 = datetime(2026, 11, 30, 12, 0, tzinfo=timezone.utc)


class FakeClock:
    def __init__(self, now=T0):
        self.now = now

    def __call__(self):
        return self.now


@pytest.fixture
def clock():
    return FakeClock()


@pytest.fixture
def mem(tmp_path, clock):
    return CustomerMemory(tmp_path / "state" / "memory.sqlite", clock=clock)


def test_fact_kinds():
    assert FACT_KINDS == ("refund_issued", "preference", "escalation_outcome")


def test_recall_returns_five_most_recent(mem, clock):
    for i in range(7):
        clock.now = T0 + timedelta(minutes=i)
        assert mem.save("CUST-1", "preference", f"fact {i}")
    assert mem.recall("CUST-1") == [f"preference: fact {i}" for i in (6, 5, 4, 3, 2)]


def test_recall_ties_newer_insert_first(mem):
    mem.save("CUST-1", "preference", "first")
    mem.save("CUST-1", "refund_issued", "second")
    assert mem.recall("CUST-1") == ["refund_issued: second", "preference: first"]


def test_recall_empty_for_unknown_customer(mem):
    assert mem.recall("CUST-404") == []


def test_facts_older_than_180_days_ignored(mem, clock):
    mem.save("CUST-1", "preference", "old")
    clock.now = T0 + timedelta(days=180, seconds=1)
    assert mem.recall("CUST-1") == []


def test_fact_exactly_180_days_old_kept(mem, clock):
    mem.save("CUST-1", "preference", "edge")
    clock.now = T0 + timedelta(days=180)
    assert mem.recall("CUST-1") == ["preference: edge"]


def test_old_facts_do_not_use_up_the_limit(mem, clock):
    mem.save("CUST-1", "preference", "ancient")
    clock.now = T0 + timedelta(days=200)
    mem.save("CUST-1", "preference", "fresh")
    assert mem.recall("CUST-1") == ["preference: fresh"]


def test_unknown_kind_rejected(mem):
    assert mem.save("CUST-1", "favourite_colour", "blue") is False
    assert mem.recall("CUST-1") == []


@pytest.mark.parametrize("text", ["", "   ", "\n\t"])
def test_blank_text_rejected(mem, text):
    assert mem.save("CUST-1", "preference", text) is False
    assert mem.recall("CUST-1") == []


def test_text_length_limit(mem):
    assert mem.save("CUST-1", "preference", "x" * 201) is False
    assert mem.save("CUST-1", "preference", "x" * 200) is True
    assert mem.recall("CUST-1") == ["preference: " + "x" * 200]


@pytest.mark.parametrize("cid", ["", "  "])
def test_blank_customer_rejected(mem, cid):
    assert mem.save(cid, "preference", "hello") is False


def test_customer_a_facts_never_in_customer_b_recall(mem):
    mem.save("CUST-A", "preference", "likes email")
    mem.save("CUST-B", "refund_issued", "refund 20")
    assert mem.recall("CUST-A") == ["preference: likes email"]
    assert mem.recall("CUST-B") == ["refund_issued: refund 20"]


def test_prefix_sharing_ids_are_isolated(mem):
    mem.save("CUST-1", "preference", "one")
    mem.save("CUST-10", "preference", "ten")
    assert mem.recall("CUST-1") == ["preference: one"]
    assert mem.recall("CUST-10") == ["preference: ten"]


def test_memory_survives_reopen(tmp_path, clock):
    path = tmp_path / "memory.sqlite"
    CustomerMemory(path, clock=clock).save("CUST-1", "escalation_outcome", "resolved by human")
    assert CustomerMemory(path, clock=clock).recall("CUST-1") == ["escalation_outcome: resolved by human"]


def test_custom_limit_and_ttl(tmp_path, clock):
    m = CustomerMemory(tmp_path / "m.sqlite", clock=clock, recall_limit=1, ttl_days=1)
    m.save("C", "preference", "a")
    clock.now = T0 + timedelta(hours=1)
    m.save("C", "preference", "b")
    assert m.recall("C") == ["preference: b"]
    clock.now = T0 + timedelta(days=1, hours=2)
    assert m.recall("C") == []


@pytest.mark.parametrize("cid", ["john.doe", "jane.doe@example.com", ".", "..", "a/b", "ü-客户", "50%", "x\ud800y"])
def test_unusual_ids_round_trip(mem, cid):
    assert mem.save(cid, "preference", "hello") is True
    assert mem.recall(cid) == ["preference: hello"]


def test_ids_colliding_under_naive_encoding_stay_isolated(mem):
    mem.save("a.b", "preference", "dot")
    mem.save("a%2Eb", "preference", "escaped")
    assert mem.recall("a.b") == ["preference: dot"]
    assert mem.recall("a%2Eb") == ["preference: escaped"]


def test_nul_in_id_is_accepted_and_isolated(mem):
    # Decision: NUL ids are encoded (not rejected), so they work like any other id.
    assert mem.save("a\x00b", "preference", "nul") is True
    assert mem.recall("a\x00b") == ["preference: nul"]
    assert mem.recall("a") == []


@pytest.mark.parametrize("cid", [None, "", "   ", 5, b"x"])
def test_bad_ids_give_false_and_empty(mem, cid):
    assert mem.save(cid, "preference", "hello") is False
    assert mem.recall(cid) == []


def test_concurrent_first_use_of_a_fresh_store_does_not_fail(tmp_path):
    """Two tickets' recall_memory nodes run in executor threads; the first setup() of a fresh db must not race."""
    import threading

    errors = []
    for round_ in range(40):
        memory = CustomerMemory(tmp_path / f"fresh-{round_}.sqlite")
        gate = threading.Barrier(4, timeout=10)

        def use():
            gate.wait()
            try:
                memory.recall("CUST-1")
            except Exception as exc:  # noqa: BLE001 - collected for the assertion
                errors.append(type(exc).__name__)

        threads = [threading.Thread(target=use) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(20)
    assert errors == []

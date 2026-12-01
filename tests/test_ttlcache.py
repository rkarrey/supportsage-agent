from supportsage_agent.ttlcache import TTLCache, normalize_query


def test_normalize_query_equates_case_and_spacing():
    assert normalize_query("  How  do I\tRESET  it ") == normalize_query("how do i reset it")


def test_cache_expires_after_ttl():
    now = [0.0]
    c = TTLCache(10, clock=lambda: now[0])
    c.set("k", 1)
    now[0] = 9.9
    assert c.get("k") == 1
    now[0] = 10.1
    assert c.get("k") is None

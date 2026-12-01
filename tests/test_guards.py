import math

from supportsage_agent.guards import refund_check


def test_refund_check_boundaries():
    for bad in (0, -1, math.nan, math.inf, "50", True):
        assert refund_check(bad, 200.0) == "invalid"
    assert refund_check(200.0, 200.0) == "ok"
    assert refund_check(200.01, 200.0) == "over_limit"

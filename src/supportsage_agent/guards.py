"""Deterministic guard functions enforced in code, never by the model."""

from __future__ import annotations

import math
from typing import Literal


def refund_check(amount: object, limit: float) -> Literal["ok", "over_limit", "invalid"]:
    """Classify a proposed refund amount against the limit."""
    if isinstance(amount, bool) or not isinstance(amount, (int, float)):
        return "invalid"
    if not math.isfinite(amount) or amount <= 0:
        return "invalid"
    return "over_limit" if amount > limit else "ok"

"""Loaders for the synthetic customer accounts and past-ticket history."""

from __future__ import annotations

import json


def load_accounts(settings) -> dict[str, dict]:
    path = settings.mock_dir / "accounts.json"
    return json.loads(path.read_text(encoding="utf-8"))


def load_history(settings) -> dict[str, list[dict]]:
    path = settings.mock_dir / "tickets.json"
    return json.loads(path.read_text(encoding="utf-8"))

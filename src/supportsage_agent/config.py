# Adapted from Week 2 SupportSage RAG (supportsage-rag/src/supportsage/config.py), extended for Week 3.
"""Central configuration. All provider settings come from environment variables (.env).

Swapping the model provider (Nebius, OpenAI, a local server) is a change to .env only.
The API key is never logged or printed.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]  # this repo (src/supportsage_agent/config.py)
load_dotenv(PROJECT_ROOT / ".env")


def _get(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def _get_float(name: str, default: float = 0.0) -> float:
    raw = _get(name)
    return float(raw) if raw else default


@dataclass(frozen=True)
class Settings:
    # Provider (OpenAI-compatible endpoint)
    api_key: str = field(default_factory=lambda: _get("NEBIUS_API_KEY"), repr=False)
    base_url: str = field(default_factory=lambda: _get("NEBIUS_BASE_URL", "https://api.tokenfactory.nebius.com/v1/"))
    chat_model: str = field(default_factory=lambda: _get("CHAT_MODEL"))
    judge_model: str = field(default_factory=lambda: _get("JUDGE_MODEL", "deepseek-ai/DeepSeek-V4.1-Flash-1017"))
    embedding_model: str = field(default_factory=lambda: _get("EMBEDDING_MODEL"))

    # Paths
    raw_data_dir: Path = PROJECT_ROOT / "data" / "raw"
    eval_dir: Path = PROJECT_ROOT / "data" / "eval"
    chroma_dir: Path = PROJECT_ROOT / ".chroma"
    results_dir: Path = PROJECT_ROOT / "eval" / "results"
    mock_dir: Path = PROJECT_ROOT / "data" / "mock"
    audit_path: Path = PROJECT_ROOT / "data" / "audit" / "audit.jsonl"  # git-ignored
    state_db: Path = PROJECT_ROOT / "data" / "state" / "state.sqlite"  # git-ignored
    memory_db: Path = PROJECT_ROOT / "data" / "state" / "memory.sqlite"  # git-ignored
    control_db: Path = PROJECT_ROOT / "data" / "state" / "control.sqlite"  # pause flag, own file (R19); git-ignored

    # Retrieval settings (starting points; tuned in the iterations, see docs/decision-log.md)
    chunk_size: int = 500
    chunk_overlap: int = 100
    top_k_candidates: int = 20
    top_k_final: int = 5
    rrf_k: int = 60
    dense_weight: float = 0.5
    bm25_weight: float = 0.5
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    structured_output_method: str = "json_schema"  # how the chat model returns the structured Answer

    # Agent settings (Week 3)
    refund_limit: float = 200.0
    step_limit: int = 25
    search_cap: int = 3
    min_rerank_score: float = -3.0
    retries: int = 2
    backoff_s: tuple[float, ...] = (1.0, 2.0)
    timeout_read_s: float = 10.0
    timeout_search_s: float = 20.0
    timeout_write_s: float = 10.0
    timeout_chat_s: float = 60.0
    warmup_timeout_s: float = 120.0  # the service's one warm-up search (builds the retriever, loads the reranker)
    memory_recall: int = 5
    memory_ttl_days: int = 180
    kb_cache_ttl_s: int = 86400
    read_cache_ttl_s: int = 60
    signal_window: int = 20
    warn_escalation: float = 0.5
    warn_tool_failure: float = 0.15
    warn_low_confidence: float = 0.4
    warn_override: float = 0.4
    price_in_per_mtok: float = field(default_factory=lambda: _get_float("PRICE_IN_PER_MTOK"))
    price_out_per_mtok: float = field(default_factory=lambda: _get_float("PRICE_OUT_PER_MTOK"))

    def missing(self) -> list[str]:
        """Names of required settings that are empty."""
        required = {
            "NEBIUS_API_KEY": self.api_key,
            "NEBIUS_BASE_URL": self.base_url,
            "CHAT_MODEL": self.chat_model,
            "EMBEDDING_MODEL": self.embedding_model,
        }
        return [name for name, value in required.items() if not value]


def get_settings() -> Settings:
    return Settings()

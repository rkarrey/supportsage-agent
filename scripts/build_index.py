"""Build the knowledge-base index: ingest data/raw, chunk, embed (Nebius) and write .chroma/.

Ported from the Week 2 command `python -m supportsage.indexing`.
Run:  uv run python scripts/build_index.py
"""

from supportsage_agent.retrieval.indexing import build_index

if __name__ == "__main__":
    for key, value in build_index().items():
        print(f"{key}: {value}")

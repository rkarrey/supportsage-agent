# Adapted from Week 2 SupportSage RAG (supportsage-rag/src/supportsage/ingest.py).
"""Ingestion and cleaning.

Loads the raw Markdown corpus, parses the front-matter metadata, cleans the text
(strip markup, decode entities, drop ticket boilerplate, normalise whitespace) and
reports what changed since the last run via a content-hash manifest (freshness).

Run:  uv run python scripts/build_index.py
"""

from __future__ import annotations

import hashlib
import html
import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from langchain_core.documents import Document

from supportsage_agent.config import PROJECT_ROOT, Settings, get_settings

REQUIRED_FIELDS = ("source_id", "title", "doc_type", "product_area", "updated_at", "owner")
DEFAULT_MANIFEST = PROJECT_ROOT / ".cache" / "ingest_manifest.json"

_FRONT_MATTER = re.compile(r"\A---\r?\n(.*?)\r?\n---\r?\n?(.*)\Z", re.S)
_BR_TAG = re.compile(r"<\s*br\s*/?\s*>", re.I)
_ANY_TAG = re.compile(r"<[^>\n]+>")
# A line that is just "--" starts the signature block of a ticket; everything after it is boilerplate.
_SIGNATURE_START = re.compile(r"^--\s*$", re.M)


def parse_front_matter(text: str) -> tuple[dict[str, str], str]:
    """Split a Markdown file into (metadata, body). Raises ValueError if no front matter."""
    m = _FRONT_MATTER.match(text)
    if not m:
        raise ValueError("document has no front-matter block")
    meta: dict[str, str] = {}
    for line in m.group(1).splitlines():
        if ":" in line:
            key, value = line.split(":", 1)  # only the first colon splits, titles may contain colons
            meta[key.strip()] = value.strip()
    return meta, m.group(2)


def clean_text(text: str, doc_type: str) -> str:
    """Clean a document body. Idempotent."""
    text = unicodedata.normalize("NFKC", text)
    text = _BR_TAG.sub("\n", text)
    text = _ANY_TAG.sub("", text)
    text = html.unescape(text)
    if doc_type == "ticket":
        sig = _SIGNATURE_START.search(text)
        if sig:
            text = text[: sig.start()]
    text = "\n".join(line.rstrip() for line in text.splitlines())
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_documents(raw_dir: Path) -> list[Document]:
    """Load, parse and clean every Markdown file under raw_dir."""
    documents: list[Document] = []
    for path in sorted(Path(raw_dir).rglob("*.md")):
        raw = path.read_text(encoding="utf-8")
        meta, body = parse_front_matter(raw)
        missing = [f for f in REQUIRED_FIELDS if not meta.get(f)]
        if missing:
            raise ValueError(f"{path.name}: missing front-matter fields {missing}")
        body = clean_text(body, meta["doc_type"])
        if not body.startswith("# "):
            body = f"# {meta['title']}\n\n{body}"  # tickets have no heading; make the title searchable
        meta["source_path"] = path.relative_to(raw_dir).as_posix()
        meta["content_hash"] = content_hash(raw)  # hash of the raw file so any edit is detected
        documents.append(Document(page_content=body, metadata=meta))
    return documents


@dataclass
class IngestResult:
    documents: list[Document]
    new: int = 0
    changed: int = 0
    unchanged: int = 0
    removed: int = 0
    changed_ids: list[str] = field(default_factory=list)

    def summary(self) -> str:
        return (
            f"{len(self.documents)} documents | new={self.new} changed={self.changed} "
            f"unchanged={self.unchanged} removed={self.removed}"
        )


def ingest(settings: Settings | None = None, manifest_path: Path = DEFAULT_MANIFEST) -> IngestResult:
    """Load and clean the corpus and compare it with the manifest from the last run."""
    settings = settings or get_settings()
    documents = load_documents(settings.raw_data_dir)

    previous: dict[str, str] = {}
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))

    result = IngestResult(documents=documents)
    current: dict[str, str] = {}
    for doc in documents:
        sid, h = doc.metadata["source_id"], doc.metadata["content_hash"]
        current[sid] = h
        if sid not in previous:
            result.new += 1
            result.changed_ids.append(sid)
        elif previous[sid] != h:
            result.changed += 1
            result.changed_ids.append(sid)
        else:
            result.unchanged += 1
    result.removed = len(set(previous) - set(current))

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(current, indent=2, sort_keys=True), encoding="utf-8")
    return result


if __name__ == "__main__":
    res = ingest()
    print(res.summary())
    by_type: dict[str, int] = {}
    for d in res.documents:
        by_type[d.metadata["doc_type"]] = by_type.get(d.metadata["doc_type"], 0) + 1
    print("by type:", by_type)

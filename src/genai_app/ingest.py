"""Ingestion pipeline: load -> redact PII -> chunk -> metadata -> de-duplicate -> store (Chroma)."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path

import chromadb
from chromadb.config import Settings
from chromadb.utils.embedding_functions.onnx_mini_lm_l6_v2 import ONNXMiniLM_L6_V2

from genai_app import config
from genai_app.pii import redact


# ---------------------------------------------------------------- loading
class _TextExtractor(HTMLParser):
    """Naive HTML->text loader. Like many real loaders it does NOT drop hidden elements,
    which is exactly how indirect prompt injection reaches a RAG index."""

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag, attrs):  # noqa: ANN001
        if tag in {"script", "style", "title"}:
            self._skip += 1

    def handle_endtag(self, tag):  # noqa: ANN001
        if tag in {"script", "style", "title"} and self._skip:
            self._skip -= 1

    def handle_data(self, data):  # noqa: ANN001
        if not self._skip and data.strip():
            self.parts.append(data.strip())


def _terminate(line: str) -> str:
    """Give headings/fragments sentence punctuation so they never merge with the next sentence."""
    return line if line.endswith((".", "!", "?", ":")) else line + "."


def load_text(path: Path) -> str:
    raw = path.read_text(encoding="utf-8")
    if path.suffix.lower() in {".html", ".htm"}:
        parser = _TextExtractor()
        parser.feed(raw)
        lines = parser.parts
    else:  # Markdown: drop heading markers, keep text
        lines = [line.lstrip("#").strip() for line in raw.splitlines() if line.strip()]
    return "\n".join(_terminate(line) for line in lines)


def load_documents(manifest_path: Path = config.MANIFEST_PATH) -> list[dict]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    docs = []
    for entry in manifest["documents"]:
        path = manifest_path.parent / "docs" / entry["file"]
        docs.append({**entry, "source": entry["file"], "text": load_text(path)})
    return docs


# ---------------------------------------------------------------- chunking
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_SPLIT.split(text) if s and s.strip()]


def chunk_text(text: str, chunk_size: int = config.CHUNK_SIZE) -> list[str]:
    """Pack whole sentences into chunks of at most chunk_size characters."""
    chunks: list[str] = []
    current = ""
    for sentence in split_sentences(text):
        while len(sentence) > chunk_size:  # pathological long sentence: hard split
            if current:
                chunks.append(current)
                current = ""
            chunks.append(sentence[:chunk_size])
            sentence = sentence[chunk_size:].strip()
        candidate = f"{current} {sentence}".strip()
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            chunks.append(current)
            current = sentence
    if current:
        chunks.append(current)
    return chunks


def content_hash(text: str) -> str:
    normalized = " ".join(text.lower().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- store
class ProjectLocalMiniLM(ONNXMiniLM_L6_V2):
    """Chroma's built-in default embedding (all-MiniLM-L6-v2 via ONNX Runtime, no PyTorch),
    with the model cached inside the project instead of ~/.cache."""

    DOWNLOAD_PATH = config.EMBEDDING_CACHE_DIR / ONNXMiniLM_L6_V2.MODEL_NAME


def embedding_function() -> ProjectLocalMiniLM:
    return ProjectLocalMiniLM()


def get_collection(chroma_path: Path | None = None, name: str | None = None):
    client = chromadb.PersistentClient(
        path=str(chroma_path or config.CHROMA_PATH),
        settings=Settings(anonymized_telemetry=False),
    )
    return client.get_or_create_collection(
        name=name or config.COLLECTION_NAME,
        embedding_function=embedding_function(),
        configuration={"hnsw": {"space": "cosine"}},
    )


@dataclass
class IngestReport:
    docs_loaded: int = 0
    chunks_created: int = 0
    duplicates_skipped: int = 0
    chunks_stored: int = 0
    pii_redactions: int = 0
    duplicate_doc_ids: list[str] = field(default_factory=list)


def build_chunks(docs: list[dict], report: IngestReport) -> list[dict]:
    seen: set[str] = set()
    records: list[dict] = []
    for doc in docs:
        clean, n_redacted = redact(doc["text"])  # PII is removed BEFORE chunking/storage
        report.pii_redactions += n_redacted
        doc_dup = True
        for i, chunk in enumerate(chunk_text(clean)):
            report.chunks_created += 1
            h = content_hash(chunk)
            if h in seen:
                report.duplicates_skipped += 1
                continue
            doc_dup = False
            seen.add(h)
            records.append(
                {
                    "id": f"chunk-{h[:16]}",  # content-addressed id => idempotent upserts
                    "text": chunk,
                    "metadata": {
                        "doc_id": doc["doc_id"],
                        "title": doc["title"],
                        "access_level": doc["access_level"],
                        "source": doc["source"],
                        "chunk_index": i,
                        "content_hash": h,
                        "pii_redacted": n_redacted > 0,
                    },
                }
            )
        if doc_dup:
            report.duplicate_doc_ids.append(doc["doc_id"])
    return records


def ingest(chroma_path: Path | None = None, collection_name: str | None = None,
           manifest_path: Path = config.MANIFEST_PATH) -> IngestReport:
    report = IngestReport()
    docs = load_documents(manifest_path)
    report.docs_loaded = len(docs)
    records = build_chunks(docs, report)
    collection = get_collection(chroma_path, collection_name)
    if records:
        collection.upsert(
            ids=[r["id"] for r in records],
            documents=[r["text"] for r in records],
            metadatas=[r["metadata"] for r in records],
        )
    report.chunks_stored = len(records)
    return report


if __name__ == "__main__":
    print(ingest())

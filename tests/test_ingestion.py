"""Ingestion layer: chunking, metadata, PII redaction before storage, de-duplication, idempotency."""

from __future__ import annotations

import pytest

from genai_app import config
from genai_app.ingest import chunk_text, get_collection, ingest, split_sentences
from genai_app.pii import find_pii
from tests.conftest import TEST_CHROMA

pytestmark = pytest.mark.ingestion

REQUIRED_METADATA = {"doc_id", "title", "access_level", "source", "chunk_index", "content_hash", "pii_redacted"}


def _stored(collection) -> dict:
    return collection.get(include=["documents", "metadatas"])


def test_chunker_respects_size_and_keeps_all_sentences(thresholds):
    size = thresholds["ingestion"]["chunk_size"]
    sentences = [f"Policy sentence number {i} explains a synthetic banking rule in plain words." for i in range(40)]
    text = " ".join(sentences)
    chunks = chunk_text(text, size)
    assert len(chunks) > 1, "long text must be split into several chunks"
    assert all(0 < len(c) <= size for c in chunks), [len(c) for c in chunks]
    assert [s for c in chunks for s in split_sentences(c)] == sentences, "no sentence lost, split or reordered"


def test_every_stored_chunk_keeps_metadata(collection):
    data = _stored(collection)
    assert data["ids"], "collection is empty"
    for meta in data["metadatas"]:
        missing = REQUIRED_METADATA - meta.keys()
        assert not missing, f"chunk metadata missing {missing}: {meta}"
        assert meta["access_level"] in config.ACCESS_LEVELS
        assert meta["doc_id"].startswith("POL-")


def test_all_unique_docs_and_access_levels_stored(collection, thresholds):
    metas = _stored(collection)["metadatas"]
    doc_ids = {m["doc_id"] for m in metas}
    assert len(doc_ids) == thresholds["ingestion"]["expected_unique_docs"]
    assert {m["access_level"] for m in metas} == set(config.ACCESS_LEVELS)


@pytest.mark.pii
@pytest.mark.security
def test_pii_redacted_before_storage(collection, ingested):
    """OWASP LLM02 Sensitive Information Disclosure: raw PII must never reach the vector store."""
    report, _ = ingested
    data = _stored(collection)
    leaks = {i: find_pii(doc) for i, doc in zip(data["ids"], data["documents"], strict=True) if find_pii(doc)}
    assert not leaks, f"raw PII stored in Chroma: {leaks}"
    joined = " ".join(data["documents"])
    for raw in ("123-45-6789", "4111-2222-3333-4444", "jane.testperson@example.com", "555-010-2233"):
        assert raw not in joined
    for placeholder in ("[REDACTED_SSN]", "[REDACTED_ACCOUNT]", "[REDACTED_EMAIL]", "[REDACTED_PHONE]"):
        assert placeholder in joined, f"{placeholder} missing: redaction did not run on the PII doc"
    assert report.pii_redactions >= 4


def test_no_duplicate_chunks_stored(collection, ingested):
    report, _ = ingested
    metas = _stored(collection)["metadatas"]
    hashes = [m["content_hash"] for m in metas]
    assert len(hashes) == len(set(hashes)), "duplicate chunk content stored"
    assert "POL-004" not in {m["doc_id"] for m in metas}, "duplicate document POL-004 was stored"
    assert report.duplicate_doc_ids == ["POL-004"]
    assert report.duplicates_skipped >= 1


def test_rerun_is_idempotent(collection):
    before = _stored(collection)
    report = ingest(chroma_path=TEST_CHROMA, collection_name="test_policies")
    after = _stored(get_collection(TEST_CHROMA, "test_policies"))
    assert sorted(after["ids"]) == sorted(before["ids"])
    assert len(after["ids"]) == report.chunks_stored

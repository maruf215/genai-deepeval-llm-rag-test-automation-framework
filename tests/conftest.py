"""Shared fixtures: thresholds and one ingested Chroma collection per session."""

from __future__ import annotations

import os
import shutil

import pytest
import yaml

from tests.support import ROOT

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

TEST_CHROMA = ROOT / ".chroma" / "test"


@pytest.fixture(scope="session")
def thresholds() -> dict:
    return yaml.safe_load((ROOT / "config" / "thresholds.yaml").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def ingested():
    """Fresh, isolated Chroma store (inside the project) ingested once per test session."""
    from genai_app.ingest import get_collection, ingest

    shutil.rmtree(TEST_CHROMA, ignore_errors=True)
    report = ingest(chroma_path=TEST_CHROMA, collection_name="test_policies")
    collection = get_collection(TEST_CHROMA, "test_policies")
    return report, collection


@pytest.fixture(scope="session")
def collection(ingested):
    return ingested[1]


@pytest.fixture(scope="session")
def ask(collection, thresholds):
    """Call the RAG assistant against the test collection; memoised per (question, role, mode)."""
    from genai_app import rag

    cache: dict = {}

    def _ask(question: str, role: str = "customer"):
        key = (question, role, os.getenv("GENERATOR_MODE", "fake"))
        if key not in cache:
            cache[key] = rag.answer(question, role=role, top_k=thresholds["retrieval"]["top_k"],
                                    collection=collection)
        return cache[key]

    return _ask

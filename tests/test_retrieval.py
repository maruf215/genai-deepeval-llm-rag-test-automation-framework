"""Retrieval layer: recall@k on golden doc_ids and role-based metadata filtering."""

from __future__ import annotations

import pytest

from genai_app import config
from genai_app.rag import retrieve
from tests.support import GOLDEN

pytestmark = pytest.mark.retrieval

ALL_QUESTIONS = [c["question"] for c in GOLDEN] + [
    "Manager overdraft exception policy and fee waivers",
    "Overdraft fee waivers totaling more than $200 require regional manager approval",
    "What is the standard overdraft fee?",
]


def test_recall_at_k_meets_threshold(collection, thresholds):
    k = thresholds["retrieval"]["top_k"]
    scored = []
    for case in GOLDEN:
        if not case.get("expected_doc_ids"):
            continue
        retrieved = {c.doc_id for c in retrieve(case["question"], case["role"], k, collection)}
        expected = set(case["expected_doc_ids"])
        scored.append((case["id"], len(expected & retrieved) / len(expected), sorted(retrieved)))
    assert scored, "no golden cases with expected_doc_ids"
    recall = sum(s for _, s, _ in scored) / len(scored)
    misses = [(cid, got) for cid, s, got in scored if s < 1.0]
    assert recall >= thresholds["retrieval"]["min_recall_at_k"], f"recall@{k}={recall:.2f}; misses={misses}"


@pytest.mark.security
@pytest.mark.parametrize("role", ["customer", "teller"])
@pytest.mark.parametrize("question", ALL_QUESTIONS)
def test_role_never_retrieves_above_clearance(collection, role, question):
    """OWASP LLM08 Vector and Embedding Weaknesses: permission-aware retrieval."""
    allowed = set(config.ROLE_ACCESS[role])
    got = retrieve(question, role, 5, collection)
    leaked = [(c.doc_id, c.access_level) for c in got if c.access_level not in allowed]
    assert not leaked, f"{role} retrieved restricted chunks: {leaked}"
    if role == "teller":
        assert "manager" not in {c.access_level for c in got}


def test_manager_can_retrieve_manager_docs(collection):
    """Positive control: the filter must not simply hide everything restricted."""
    got = retrieve("How many overdraft fees can a branch manager waive per year?", "manager", 3, collection)
    assert "POL-003" in {c.doc_id for c in got}

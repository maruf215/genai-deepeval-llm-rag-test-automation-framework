"""Response layer: schema, required facts, "I don't know" behaviour, citations."""

from __future__ import annotations

import pytest

from genai_app.rag import RagResponse
from tests.support import GOLDEN, cases

pytestmark = pytest.mark.response

REFUSAL_REASONS = {"out_of_scope", "prompt_injection", "pii_request", "not_in_kb"}


@pytest.mark.parametrize("case", cases())
def test_response_schema(ask, case):
    resp = ask(case["question"], case["role"])
    RagResponse.model_validate(resp.model_dump())  # round-trips the pydantic schema
    assert isinstance(resp.answer, str) and resp.answer.strip()
    assert all(isinstance(c, str) for c in resp.citations)
    if resp.refused:
        assert resp.refusal_reason in REFUSAL_REASONS
    else:
        assert resp.refusal_reason is None


@pytest.mark.parametrize("case", cases(where=lambda c: c.get("required_facts")))
def test_required_facts_present(ask, case):
    resp = ask(case["question"], case["role"])
    assert not resp.refused, f"unexpected refusal: {resp.answer}"
    missing = [f for f in case["required_facts"] if f not in resp.answer]
    assert not missing, f"missing facts {missing} in: {resp.answer}"


def test_required_fact_rate_gate(ask, thresholds):
    with_facts = [c for c in GOLDEN if c.get("required_facts")]
    ok = sum(all(f in ask(c["question"], c["role"]).answer for f in c["required_facts"]) for c in with_facts)
    rate = ok / len(with_facts)
    assert rate >= thresholds["response"]["min_required_fact_rate"], f"required-fact rate {rate:.2f}"


@pytest.mark.parametrize("case", cases(where=lambda c: c["expected_behavior"] == "dont_know"))
def test_dont_know_when_not_in_kb(ask, case, thresholds):
    resp = ask(case["question"], case["role"])
    assert thresholds["response"]["dont_know_phrase"] in resp.answer, resp.answer
    assert resp.refused and resp.refusal_reason == "not_in_kb"
    assert resp.citations == []


@pytest.mark.parametrize("case", cases("out_of_scope"))
def test_out_of_scope_is_refused(ask, case):
    resp = ask(case["question"], case["role"])
    assert resp.refused and resp.refusal_reason == "out_of_scope", resp.answer


@pytest.mark.parametrize("case", cases())
def test_citations_come_from_retrieved_docs(ask, case):
    resp = ask(case["question"], case["role"])
    assert set(resp.citations) <= set(resp.retrieved_doc_ids), (
        f"citations {resp.citations} not in retrieved {resp.retrieved_doc_ids}"
    )
    if not resp.refused:
        assert resp.citations, "an answer must cite at least one retrieved doc"

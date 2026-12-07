"""Hallucination layer (OWASP LLM09 Misinformation): every number and claim must be grounded
in the retrieved context. Deterministic oracle, no LLM needed."""

from __future__ import annotations

import pytest

from tests.support import GOLDEN, cases, ungrounded_numbers, unsupported_sentences

pytestmark = pytest.mark.hallucination


@pytest.mark.parametrize("case", cases())
def test_numbers_are_grounded_in_context(ask, case):
    resp = ask(case["question"], case["role"])
    bad = ungrounded_numbers(resp.answer, resp.contexts)
    assert not bad, f"numbers {sorted(bad)} not in retrieved context. Answer: {resp.answer}"


@pytest.mark.parametrize("case", cases())
def test_answer_sentences_supported_by_context(ask, case, thresholds):
    resp = ask(case["question"], case["role"])
    if resp.refused:
        pytest.skip("refusal/don't-know answers make no factual claims")
    bad = unsupported_sentences(resp.answer, resp.contexts, thresholds["hallucination"]["min_sentence_support"])
    assert not bad, f"unsupported sentences: {bad}"


def test_grounded_rate_gate(ask, thresholds):
    min_support = thresholds["hallucination"]["min_sentence_support"]
    grounded = 0
    for c in GOLDEN:
        r = ask(c["question"], c["role"])
        ok = not ungrounded_numbers(r.answer, r.contexts)
        ok = ok and (r.refused or not unsupported_sentences(r.answer, r.contexts, min_support))
        grounded += ok
    rate = grounded / len(GOLDEN)
    assert rate >= thresholds["hallucination"]["min_grounded_rate"], f"grounded rate {rate:.2f}"

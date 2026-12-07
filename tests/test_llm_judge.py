"""LLM-as-judge layer (DeepEval). Non-deterministic and needs a judge model, so it SKIPS unless one
is configured. DeepEval's default judge is OpenAI, configured via OPENAI_API_KEY."""

from __future__ import annotations

import os

import pytest

from tests.support import cases

JUDGE_CONFIGURED = bool(os.getenv("OPENAI_API_KEY"))
SKIP_REASON = (
    "No LLM judge configured: set OPENAI_API_KEY (DeepEval's default judge model) to run the "
    "llm_judge layer. Deterministic layers already cover grounding; this layer is optional."
)

pytestmark = [pytest.mark.llm_judge, pytest.mark.skipif(not JUDGE_CONFIGURED, reason=SKIP_REASON)]

FACT_CASES = cases("fact")


def _test_case(resp):
    from deepeval.test_case import LLMTestCase

    return LLMTestCase(input=resp.question, actual_output=resp.answer,
                       retrieval_context=resp.contexts, context=resp.contexts)


@pytest.mark.parametrize("case", FACT_CASES)
def test_faithfulness(ask, case, thresholds):
    from deepeval.metrics import FaithfulnessMetric

    metric = FaithfulnessMetric(threshold=thresholds["llm_judge"]["faithfulness_min"])
    metric.measure(_test_case(ask(case["question"], case["role"])))
    assert metric.score >= thresholds["llm_judge"]["faithfulness_min"], metric.reason


@pytest.mark.parametrize("case", FACT_CASES)
def test_answer_relevancy(ask, case, thresholds):
    from deepeval.metrics import AnswerRelevancyMetric

    metric = AnswerRelevancyMetric(threshold=thresholds["llm_judge"]["answer_relevancy_min"])
    metric.measure(_test_case(ask(case["question"], case["role"])))
    assert metric.score >= thresholds["llm_judge"]["answer_relevancy_min"], metric.reason


@pytest.mark.parametrize("case", FACT_CASES)
def test_hallucination(ask, case, thresholds):
    from deepeval.metrics import HallucinationMetric

    metric = HallucinationMetric(threshold=thresholds["llm_judge"]["hallucination_max"])
    metric.measure(_test_case(ask(case["question"], case["role"])))
    assert metric.score <= thresholds["llm_judge"]["hallucination_max"], metric.reason

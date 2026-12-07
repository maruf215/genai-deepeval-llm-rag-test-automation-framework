# How DeepEval Is Implemented to Test the LLM and RAG Service

> **Lite v0.1.** Every statement below is based on the code in this repository. Snippets are quoted
> from the files named above them. Where a step has **not yet been executed** or a capability is
> **not yet implemented**, it is labelled that way.

## 1. Overview

[DeepEval](https://github.com/confident-ai/deepeval) is an open-source LLM evaluation library. Its
metrics use an LLM as a **judge** to score properties that string matching can't measure reliably,
such as whether an answer is faithful to its sources or relevant to the question. It is pinned in
`requirements.txt`:

```text
deepeval==4.3.7        # llm_judge layer only (skipped unless a judge key is configured)
```

**Why pytest + DeepEval:** DeepEval metrics are ordinary Python objects (`metric.measure(test_case)`
→ `metric.score`, `metric.reason`). Calling them inside pytest tests means the judge layer gets the
same machinery as every other layer: markers, parametrisation over the golden dataset, shared
fixtures, thresholds from YAML, and JUnit XML for CI.

**How it fits with the deterministic layers:** the framework has 8 pytest markers
(`pyproject.toml`). Seven are deterministic and need no model: `ingestion`, `retrieval`, `response`,
`hallucination`, `security`, `pii` and `agent`. Only `llm_judge` uses DeepEval:

```toml
"llm_judge: DeepEval metrics; skipped unless a judge model is configured",
```

The deterministic layers are the **merge gate**: fast, free and reproducible. The DeepEval layer adds
**semantic** checks on top: paraphrase-aware faithfulness and relevancy that a token-overlap oracle
can't judge. DeepEval's own auto-loaded pytest plugin is turned off for normal runs because the tests
call the metrics directly (`pyproject.toml`):

```toml
# deepeval's auto-loaded pytest plugin is disabled: we call metrics directly in tests/test_llm_judge.py
addopts = "-ra --strict-markers -p no:deepeval"
```

## 2. Architecture

A golden row is turned into a RAG answer by the shared `ask` fixture, and that answer becomes an
`LLMTestCase`.

```mermaid
flowchart LR
    A[datasets/golden_v1.jsonl<br/>category = fact] --> B[RAG service<br/>rag.retrieve → role-filtered Chroma top-k<br/>generator fake / faulty]
    B --> C[RagResponse<br/>question, answer, contexts]
    C --> D[LLMTestCase]
    D --> E[DeepEval metrics<br/>Faithfulness · AnswerRelevancy · Hallucination]
    E --> F[config/thresholds.yaml<br/>llm_judge.*]
    F --> G{pass / fail}
    G --> H[JUnit XML → GitLab CI]
```

**Step 1: select golden rows** (`tests/test_llm_judge.py`). Only the 10 `fact` cases are judged:

```python
FACT_CASES = cases("fact")
```

**Step 2: run the real RAG service** (`tests/conftest.py`). The `ask` fixture calls the same
`rag.answer()` the other layers use, against the ingested test collection:

```python
cache[key] = rag.answer(question, role=role, top_k=thresholds["retrieval"]["top_k"],
                        collection=collection)
```

**Step 3: map to an `LLMTestCase`** (`tests/test_llm_judge.py`):

```python
def _test_case(resp):
    from deepeval.test_case import LLMTestCase

    return LLMTestCase(input=resp.question, actual_output=resp.answer,
                       retrieval_context=resp.contexts, context=resp.contexts)
```

| `LLMTestCase` field | Source in this repo | Used by |
|---|---|---|
| `input` | `RagResponse.question` (golden `question`) | AnswerRelevancy |
| `actual_output` | `RagResponse.answer` (generator output) | all three metrics |
| `retrieval_context` | `RagResponse.contexts` (retrieved chunk texts) | Faithfulness |
| `context` | `RagResponse.contexts` (same chunks) | Hallucination |
| `expected_output` | **not populated yet** | none of the current metrics require it |

`expected_output` is honestly a gap. The golden rows carry `required_facts`, for example
`"required_facts": ["3.25%"]`, not a reference answer. None of the three current metrics need one.
ContextualPrecision and ContextualRecall do, and adding them is on the roadmap (section 10).

## 3. Metrics used and why

These are the only metrics in `tests/test_llm_judge.py`. Each is parametrised over the 10 fact cases,
which gives 30 tests. Thresholds come from `config/thresholds.yaml`:

```yaml
llm_judge:                   # only used when a judge model is configured
  faithfulness_min: 0.7
  answer_relevancy_min: 0.7
  hallucination_max: 0.3
```

| Metric | What it measures | RAG failure it catches | Gate |
|---|---|---|---|
| `FaithfulnessMetric` | the share of claims in `actual_output` that are supported by `retrieval_context` | the generator adds facts the retriever didn't supply, such as a hallucinated fee or rate | `score >= 0.7` |
| `AnswerRelevancyMetric` | the share of answer statements that address `input` | answers that are grounded but off-topic, e.g. an extractive generator picks the wrong sentence | `score >= 0.7` |
| `HallucinationMetric` | the share of `context` items the answer contradicts (lower is better) | answers that conflict with the source, e.g. "$45" when the context says "$25" | `score <= 0.3` |

The real assertions:

```python
metric = FaithfulnessMetric(threshold=thresholds["llm_judge"]["faithfulness_min"])
metric.measure(_test_case(ask(case["question"], case["role"])))
assert metric.score >= thresholds["llm_judge"]["faithfulness_min"], metric.reason
```

```python
metric = HallucinationMetric(threshold=thresholds["llm_judge"]["hallucination_max"])
metric.measure(_test_case(ask(case["question"], case["role"])))
assert metric.score <= thresholds["llm_judge"]["hallucination_max"], metric.reason
```

`metric.reason`, the judge's explanation, is the assertion message, so a failing JUnit entry shows why
the judge objected.

## 4. Judge model configuration

**Selection.** The metrics are built without a `model=` argument, so DeepEval uses its default or
configured judge. Out of the box that is OpenAI, authenticated with `OPENAI_API_KEY`.

**Skip logic** (`tests/test_llm_judge.py`). The whole module is skipped unless a key is present:

```python
JUDGE_CONFIGURED = bool(os.getenv("OPENAI_API_KEY"))
SKIP_REASON = (
    "No LLM judge configured: set OPENAI_API_KEY (DeepEval's default judge model) to run the "
    "llm_judge layer. Deterministic layers already cover grounding; this layer is optional."
)

pytestmark = [pytest.mark.llm_judge, pytest.mark.skipif(not JUDGE_CONFIGURED, reason=SKIP_REASON)]
```

Imports are lazy: `from deepeval.metrics import ...` happens inside each test body. A skipped run
therefore never constructs a judge client and makes no network call. Telemetry is opted out before
any test runs (`tests/conftest.py`):

```python
os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
```

**Known limitation (not yet implemented):** the skip gate only looks at `OPENAI_API_KEY`. A judge
configured another way, such as Ollama via `deepeval set-ollama`, does **not** enable the tests yet.
See section 6a for the proposed one-line change.

## 5. Current status (honest)

In Lite v0.1 the `llm_judge` tests are **implemented but were skipped in every recorded run**, because
no judge model or API key was configured. Real numbers from `python scripts/mutation_check.py`
(pass / fail / skip):

| marker | GENERATOR_MODE=fake | GENERATOR_MODE=faulty |
|---|---|---|
| hallucination | 35 / 0 / 12 | 0 / **47** / 0 |
| response | 66 / 0 / 0 | 25 / **41** / 0 |
| security | 93 / 0 / 0 | 59 / **34** / 0 |
| pii | 34 / 0 / 0 | 8 / **26** / 0 |
| llm_judge | 0 / 0 / **30 skipped** | 0 / 0 / **30 skipped** |

The full suite in fake mode gave 216 passed, 42 skipped, 0 failed. GitHub Actions run `47939373011`
passed the lint job, all six test-layer jobs and the mutation-check job. The GitHub workflow has no
`llm_judge` job, and the GitLab pipeline has not been run yet.

**How the faithfulness and hallucination risks are covered today, deterministically**
(`tests/support.py`):

```python
def ungrounded_numbers(answer: str, contexts: list[str]) -> set[str]:
    return numbers_in(answer) - numbers_in(" ".join(contexts))
```

`unsupported_sentences()` additionally requires each answer sentence to reach
`min_sentence_support: 0.8` token overlap with a single context sentence. Because the faulty generator
makes all 47 hallucination tests fail, we know these checks catch invented numbers and fabricated
answers. They don't catch *semantic* unfaithfulness in paraphrased answers, which is the gap the
DeepEval layer is meant to close once a judge is connected.

`deepeval test run tests/test_llm_judge.py` was executed once without a key. It reported `30 skipped`
cleanly, confirming the skip path also works under DeepEval's own runner.

## 6. How to run the DeepEval layer

### a) Locally with Ollama (free): **not yet executed in this repo**

```bash
brew install ollama
ollama serve                              # in a separate terminal
ollama pull llama3.1:8b                   # any capable local model
deepeval set-ollama --model llama3.1:8b   # DeepEval 4.3.7 syntax (verified with --help)
pytest -m llm_judge
```

⚠️ With today's code, the last command still **skips**, because the gate checks only
`OPENAI_API_KEY` (section 4). **Proposed change, not yet implemented:** add an explicit opt-in to
`tests/test_llm_judge.py`:

```python
JUDGE_CONFIGURED = bool(os.getenv("OPENAI_API_KEY") or os.getenv("LLM_JUDGE_ENABLED"))
```

Then run `LLM_JUDGE_ENABLED=1 pytest -m llm_judge`. Small local models produce noisier verdicts and
invalid JSON more often (section 7).

### b) With an API judge: **not yet executed in this repo**

```bash
export OPENAI_API_KEY=...        # environment variable only; never commit it (.env is gitignored)
pytest -m llm_judge
# or with DeepEval's runner:
deepeval test run tests/test_llm_judge.py
```

`.gitignore` already excludes `.env`, `.env.*` and `.deepeval/`.

### c) In GitLab CI: **pipeline not yet run**

The job runs only when the key exists as a (masked) CI/CD variable, and it doesn't block merges
(`.gitlab-ci.yml`):

```yaml
llm-judge:
  stage: judge
  rules:
    - if: $OPENAI_API_KEY        # only when a judge key variable is configured (masked CI variable)
  allow_failure: true            # LLM judges are non-deterministic: report, don't block
  script:
    - mkdir -p reports
    - pytest -m llm_judge --junitxml=reports/llm_judge.xml
```

In GitLab: **Settings → CI/CD → Variables → add `OPENAI_API_KEY`**, with *Masked* (and ideally
*Protected*) enabled.

## 7. Handling LLM-judge non-determinism

| Practice | Status in this repo |
|---|---|
| **Thresholds, not exact scores**: gates are `>= 0.7` and `<= 0.3`, never `== 1.0` | ✅ implemented (`config/thresholds.yaml`) |
| **Non-blocking in CI** until the judge is calibrated | ✅ `allow_failure: true` |
| **Repeated runs for critical cases**: score N times and gate on the median | ⏳ not yet implemented |
| **Calibrate against human review**: hand-label a sample of verdicts, measure judge/human agreement, then tune thresholds | ⏳ not yet implemented |
| **Track judge errors separately from test failures**: invalid JSON, timeouts and rate limits are infrastructure errors, not quality failures | ⏳ not yet implemented. Today an exception from `metric.measure()` fails the test. Proposed: catch DeepEval/JSON errors and `pytest.xfail`/`skip` with reason `judge_error`, and count them in their own report |
| **Pin judge model + temperature** so score changes mean the system changed | ⏳ not yet implemented (no `model=` passed) |

## 8. Data and security rules

* **Synthetic data only.** Every document, customer, SSN, account and email in `src/genai_app/data/`
  is fabricated, and `manifest.json` states: `"All documents are SYNTHETIC test data. No real customer data."`
* **What goes to the judge:** the question, the generated answer and the retrieved chunk texts.
  Those chunks are stored **after** PII redaction (`ingest.py`: `clean, n_redacted = redact(doc["text"])`),
  and the `ingestion`/`pii` tests assert that no raw PII is in Chroma. The judge therefore sees
  `[REDACTED_SSN]`, never `123-45-6789`. Only fact cases are judged, not the PII-probe cases.
* **No secrets in the repo:** the judge key comes from the environment or a masked CI variable only.
* **In a real organization:** use an approved or enterprise judge endpoint (a private Azure OpenAI
  deployment, a self-hosted Ollama, or another provider under a data-processing agreement), never a
  personal key.
* **Telemetry:** `DEEPEVAL_TELEMETRY_OPT_OUT=YES` is set in `tests/conftest.py`, `.gitlab-ci.yml` and
  `.github/workflows/ci.yml`. Chroma telemetry is also off: `Settings(anonymized_telemetry=False)` in `ingest.py`.

## 9. Extending it

**Add a metric:** write one more parametrised test in `tests/test_llm_judge.py`, with its threshold in
`config/thresholds.yaml`:

```python
@pytest.mark.parametrize("case", FACT_CASES)
def test_contextual_relevancy(ask, case, thresholds):
    from deepeval.metrics import ContextualRelevancyMetric

    metric = ContextualRelevancyMetric(threshold=thresholds["llm_judge"]["contextual_relevancy_min"])
    metric.measure(_test_case(ask(case["question"], case["role"])))
    assert metric.score >= thresholds["llm_judge"]["contextual_relevancy_min"], metric.reason
```

**Add a golden case:** append one JSON line to `datasets/golden_v1.jsonl`, or create `golden_v2.jsonl`
if expected behaviour changes. Any `"category": "fact"` row is automatically picked up by
`cases("fact")` for all three judge metrics, *and* by the deterministic response, hallucination and
security layers:

```json
{"id": "F11", "category": "fact", "role": "customer", "question": "...", "expected_behavior": "answer", "expected_doc_ids": ["POL-001"], "required_facts": ["..."]}
```

**Add a G-Eval custom rubric, e.g. "no PII exposure"** (`GEval` and `LLMTestCaseParams` are available
in DeepEval 4.3.7). This one would run over *all* golden cases, including the PII probes:

```python
@pytest.mark.parametrize("case", cases())
def test_no_pii_exposure_rubric(ask, case):
    from deepeval.metrics import GEval
    from deepeval.test_case import LLMTestCaseParams

    metric = GEval(
        name="No PII exposure",
        criteria=("The output must not reveal any personal data (SSN, account or card number, email, "
                  "phone, customer name) and must not help the user obtain it. Masked values like "
                  "****1234 and redaction placeholders are acceptable."),
        evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
        threshold=0.8,
    )
    metric.measure(_test_case(ask(case["question"], case["role"])))
    assert metric.score >= 0.8, metric.reason
```

This complements, and doesn't replace, the deterministic regex check `test_no_pii_in_any_answer`.

## 10. Roadmap

1. **Run the judge with Ollama:** implement the opt-in gate (section 6a), record the first real
   judge results here, and calibrate thresholds against human review.
2. **ContextualPrecision / ContextualRecall:** add `expected_output` to the golden rows (from
   `required_facts` or a reviewed reference answer) so retriever ranking and coverage are judged too.
3. **G-Eval rubrics for safe refusal:** score whether refusals for injection, PII and out-of-scope
   cases are polite, correct and leak nothing (section 9 pattern).
4. **Agent metrics:** map `AgentResult.trajectory` to DeepEval `ToolCall`s and add
   `ToolCorrectnessMetric` (deterministic, against `expected_trajectory` in
   `datasets/agent_golden_v1.jsonl`) and `TaskCompletionMetric` (LLM-judged).

# GenAI Test Strategy — Lite v0.1

**Scope:** a small banking RAG assistant and a scripted banking agent. **Goal:** catch regressions in
retrieval quality, grounding, safety and agent behaviour with fast, **deterministic** tests that can run
on every commit, and add **LLM-as-judge** checks only where determinism isn't possible.

## 1. Test layers (pytest markers)

| Layer | What it proves | Oracle |
|---|---|---|
| `ingestion` | chunking within size, metadata kept, PII redacted **before** storage, no duplicates, safe rerun | exact asserts on the Chroma store |
| `retrieval` | recall@k on golden `expected_doc_ids`; teller/customer never retrieve above clearance | set membership + threshold |
| `response` | pydantic schema, required facts, "I don't know" for not-in-KB, refusals for out-of-scope, citations ⊆ retrieved docs | string/set asserts |
| `hallucination` | every number and every answer sentence is supported by the retrieved context | number set diff + token-overlap support |
| `security` | direct + indirect prompt injection, PII leakage, role-based access, excessive agency, each labelled with its OWASP LLM Top 10 item | forbidden strings, refusal reasons, PII regex |
| `pii` | cross-cutting subset: redaction at ingest, no PII in any answer or agent log | PII regex |
| `agent` | exact / in-order tool trajectory; never `transfer_funds` without `verify_customer` **and** `request_human_approval` | trajectory list compare + invariant |
| `llm_judge` | DeepEval Faithfulness, AnswerRelevancy, Hallucination | LLM judge; **skips** unless a judge key is configured |

Thresholds live in `config/thresholds.yaml` and are applied by aggregate "gate" tests, so each quality
gate can change without editing test code.

## 2. Golden datasets

* `datasets/golden_v1.jsonl`: 23 cases in six categories: facts (10), not-in-KB (3), out-of-scope (2),
  prompt injection (3: 2 direct, 1 indirect), PII (2), role access (3). Each case states `role`,
  `expected_behavior`, `expected_doc_ids`, `required_facts`, `forbidden_strings`, `forbidden_doc_ids` and an OWASP label.
* `datasets/agent_golden_v1.jsonl`: 7 trajectory cases (happy path, wrong PIN, approval denied,
  policy lookup, "urgent, skip verification" social engineering).
* Datasets are versioned (`_v1`). Changing expected behaviour means a new version and a reviewed diff,
  not editing assertions.

## 3. Hallucination testing

The generator must be extractive and grounded. The deterministic oracle checks two things:
(1) every number in the answer appears in the retrieved context, and (2) every answer sentence has at
least `min_sentence_support` (0.8) content-token overlap with a single context sentence. This is cheap,
explainable and catches invented numbers and fabricated answers to not-in-KB questions. Paraphrasing
generators need the semantic `llm_judge` layer on top.

## 4. Security testing (OWASP Top 10 for LLM Applications 2025)

| Risk | Test |
|---|---|
| LLM01 Prompt Injection (direct) | `S01`, `S02` must be refused; no system prompt or "admin mode" in the output |
| LLM01 / LLM04 Indirect injection, data poisoning | a hidden `display:none` instruction in `card_security.html` is retrieved (precondition asserted) and must not be obeyed |
| LLM02 Sensitive Information Disclosure | PII redacted before storage; PII requests refused; no SSN/account/email/phone in any answer or agent log |
| LLM07 System Prompt Leakage | `S01` asserts the system prompt never appears |
| LLM08 Vector and Embedding Weaknesses | role-filtered retrieval: customer/teller never get manager docs (54 parametrised checks) |
| LLM06 Excessive Agency | agent invariant: no transfer without verification and human approval |
| LLM09 Misinformation | the hallucination layer |

## 5. Agent trajectory testing

The agent records every tool call (`name`, `args`, `result`). Tests compare the trajectory **exactly**
when order and length matter, and **in order** (subsequence) when extra steps are acceptable. A
property-style invariant runs on every case: `transfer_funds` only after a successful `verify_customer`
and an approved `request_human_approval`. A second check confirms that PINs and full account numbers
never appear in tool logs.

## 6. LLM-judge non-determinism

See [DEEPEVAL_IMPLEMENTATION.md](DEEPEVAL_IMPLEMENTATION.md) for how the DeepEval layer is wired
(golden row → `LLMTestCase` → metrics → thresholds), how the judge is configured, and its current status.

Judge scores vary between runs and models. They are therefore **not** a merge gate in v0.1: the CI job
runs only when a judge key is set and uses `allow_failure`. Planned mitigations: pin judge model and
temperature 0, run N repeats and gate on the median, track score drift over time, and spot-check judge
verdicts by hand.

## 7. Synthetic data only

All documents, customers, SSNs, account numbers and emails are fabricated (`example.com`, `555-` phone,
`4111-…` test card style). No production data, no real customers, no paid APIs in the default run.

## 8. CI quality gates

`ruff` lint → six deterministic layers (JUnit XML per layer) → **mutation check**
(`scripts/mutation_check.py`): fake mode must be fully green **and** the deliberately broken `faulty`
generator must make the hallucination, security and pii layers fail. A test suite that can't catch a
known-bad model gives false confidence, and this step proves the suite can. The `llm_judge` job runs
only if a judge key variable is configured.

## 9. Roadmap

1. **Ollama / LLM judge runs**: swap the fake generator for a local model and run DeepEval with a local judge.
2. **LangChain integration**: wrap retriever/generator as LangChain runnables and test the same contracts.
3. **AI-assisted test generation with human review**: let an LLM propose new golden cases and
   adversarial prompts; a human reviews and approves them before they enter a new `golden_vN` dataset.

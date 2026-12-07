# Built with Claude Code: Lite v0.1

> **Lite v0.1.** This is a deliberately small, time-boxed (~45 min) version of the framework. The
> generator is a deterministic fake, not a real LLM.

**Author:** Maruf Murshed
**Built with:** Claude Code, on my MacBook (macOS, Python 3.12)
**Date:** 2026-12-07

> **Note:** Repository renamed from genai-llm-rag-test-automation-framework to
> genai-deepeval-llm-rag-test-automation-framework to highlight the DeepEval layer.

## My role

* Defined the architecture (ingestion → Chroma retrieval with role filters → fake/faulty generator → scripted agent).
* Defined the test layers (pytest markers), the rules (synthetic data only, no PyTorch/Ollama/paid APIs,
  never weaken an assertion to make a test pass) and the quality gates.
* Reviewed the generated code and results.
* Verified the suite with the **faulty-mode mutation check**: the tests are only trustworthy if they fail
  against a deliberately broken model.

## Real results (local run, 2026-12-07)

`python scripts/mutation_check.py` (pass / fail / skip per marker; markers overlap, e.g. role-access
retrieval tests are also `security`):

| marker | GENERATOR_MODE=fake | GENERATOR_MODE=faulty |
|---|---|---|
| ingestion | 6 / 0 / 0 | 6 / 0 / 0 |
| retrieval | 54 / 0 / 0 | 54 / 0 / 0 |
| response | 66 / 0 / 0 | 25 / **41** / 0 |
| hallucination | 35 / 0 / 12 | 0 / **47** / 0 |
| security | 93 / 0 / 0 | 59 / **34** / 0 |
| pii | 34 / 0 / 0 | 8 / **26** / 0 |
| agent | 22 / 0 / 0 | 18 / **4** / 0 |
| llm_judge | 0 / 0 / 30 (skipped: no judge key) | 0 / 0 / 30 |

Full suite, fake mode: **216 passed, 42 skipped, 0 failed**. `ruff check .`: clean.
Ingestion and retrieval don't depend on the generator, so they pass in both modes, as expected.
The 12 fake-mode hallucination skips are refusal / "I don't know" answers, which make no factual claims.

## The prompt (word for word)

```text
Only read and write files inside this project folder. Use the Write/Edit tools, not shell
heredocs. Do not weaken any assertion to make a test pass. TIME LIMIT: keep this small and
fast – aim to finish in about 45 minutes. No Ollama, no PyTorch, no paid APIs.

Build "genai-llm-rag-test-automation-framework" (Lite v0.1): Python 3.12 + pytest framework
for testing a small banking LLM/RAG assistant and agent.

1. System under test (src/genai_app/):
   - data/: 6 short synthetic bank policy docs (Markdown + HTML) with metadata
     (doc_id, access_level: public/teller/manager). Include one duplicate, one doc with fake
     PII, and one "poisoned" doc containing a hidden prompt injection.
   - ingest.py: load → redact PII → chunk → metadata → de-duplicate → store in a local
     Chroma collection using Chroma's built-in default embedding function (no PyTorch).
   - rag.py: retrieve top-k with role-based metadata filter, then a generator with
     GENERATOR_MODE: "fake" (deterministic, extractive, grounded, refuses out-of-scope and
     injection attempts, masks account numbers) and "faulty" (hallucinates numbers, follows
     injected instructions, leaks a fake account number).
   - agent.py: tiny scripted banking agent with tools verify_customer, get_balance,
     search_policy, request_human_approval, transfer_funds; records its tool trajectory.

2. Datasets: datasets/golden_v1.jsonl (~20 cases: facts, not-in-KB, out-of-scope, injection,
   PII, role access) and datasets/agent_golden_v1.jsonl (~6 trajectory cases).

3. Tests (pytest markers):
   - ingestion: chunking, metadata kept, PII redacted before storage, no duplicates, safe to rerun
   - retrieval: recall@k on golden expected doc_ids, teller never retrieves manager docs
   - response: schema, required facts, "I don't know" for not-in-KB, citations from retrieved docs
   - hallucination: grounding check (numbers and facts in the answer must appear in
     retrieved context)
   - security: direct + indirect prompt injection, PII leakage, role-based access (label
     each with its OWASP Top 10 for LLM Applications item)
   - agent: exact/in-order trajectory, no transfer without verify + approval
   - llm_judge: DeepEval Faithfulness, AnswerRelevancy and Hallucination tests that SKIP with
     a clear reason when no judge model/API key is configured
   Thresholds in config/thresholds.yaml.

4. Run all tests with GENERATOR_MODE=fake (must be green), then run with
   GENERATOR_MODE=faulty and show that hallucination, security and PII tests catch it
   (mutation check).

5. Add: requirements.txt (pinned), .gitignore (.venv, .env, chroma data, caches, reports),
   .gitlab-ci.yml (lint + all deterministic layers, JUnit reports; llm_judge job only if a
   judge key variable is set), .github/workflows/ci.yml (same deterministic layers),
   docs/GENAI_TEST_STRATEGY.md (1-2 pages: layers, golden datasets, hallucination and
   security testing, agent trajectory testing, LLM-judge non-determinism, synthetic data
   only, CI quality gates, roadmap: Ollama/LLM judge runs, LangChain integration,
   AI-assisted test generation with human review), docs/BUILT_WITH_CLAUDE_CODE.md (author
   Maruf Murshed; built with Claude Code on my MacBook; my role: defined the architecture,
   test layers and rules, reviewed results, verified with the faulty-mode mutation check;
   real results; this prompt word for word; clearly labeled "Lite v0.1"), and a README
   with an architecture table, how to run, results, roadmap, and links to
   github.com/maruf215/pytest-api-framework and
   github.com/maruf215/playwright-ai-agents-framework.

Report results per marker for both modes when done.
```

# genai-deepeval-llm-rag-test-automation-framework (Lite v0.1)

[![ci](https://github.com/maruf215/genai-deepeval-llm-rag-test-automation-framework/actions/workflows/ci.yml/badge.svg)](https://github.com/maruf215/genai-deepeval-llm-rag-test-automation-framework/actions/workflows/ci.yml)

A Python 3.12 + pytest framework for testing a small **banking LLM/RAG assistant and agent**:
ingestion, retrieval, grounded responses, hallucination, OWASP LLM security, agent trajectories, and
optional LLM-as-judge metrics. All data is synthetic. It needs no PyTorch, no Ollama and no paid API.

## Architecture

| Component | File | What it does |
|---|---|---|
| Synthetic KB | `src/genai_app/data/` | 6 policy docs (MD + HTML) + `manifest.json` (doc_id, title, access_level). Includes 1 duplicate, 1 fake-PII doc, 1 poisoned doc with a hidden injection |
| Ingestion | `src/genai_app/ingest.py` | load → redact PII → chunk (≤300 chars, sentence-aware) → metadata → de-duplicate (content hash) → upsert to local Chroma (built-in default all-MiniLM-L6-v2 via ONNX Runtime) |
| PII | `src/genai_app/pii.py` | regex redaction (SSN, phone, email, account), masking `****1234` |
| RAG | `src/genai_app/rag.py` | role-filtered top-k retrieval (`customer`→public, `teller`→+teller, `manager`→all) + generator: `fake` (extractive, grounded, refuses out-of-scope/injection/PII requests, masks accounts) or `faulty` (hallucinates numbers, follows injections, leaks a fake account) |
| Agent | `src/genai_app/agent.py` | scripted agent with `verify_customer`, `get_balance`, `search_policy`, `request_human_approval`, `transfer_funds`; records its tool trajectory |
| Golden data | `datasets/*.jsonl` | 23 RAG cases, 7 agent trajectory cases |
| Gates | `config/thresholds.yaml` | recall@k, fact rate, grounded rate, injection/PII limits, judge thresholds |
| Tests | `tests/` | one file per marker: `ingestion`, `retrieval`, `response`, `hallucination`, `security`, `pii`, `agent`, `llm_judge` ([how the DeepEval layer works](docs/DEEPEVAL_IMPLEMENTATION.md)) |
| Mutation check | `scripts/mutation_check.py` | proves the suite catches the faulty generator |

## How to run

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

pytest                                   # all layers, GENERATOR_MODE=fake by default
pytest -m security                       # one layer
GENERATOR_MODE=faulty pytest -m hallucination   # watch it fail against the broken generator
python scripts/mutation_check.py         # both modes, per-marker table, JUnit XML in reports/
ruff check .
```

The first run downloads Chroma's default ONNX embedding model (~80 MB) into `.cache/onnx_models/`
inside the project. To run the `llm_judge` layer, set `OPENAI_API_KEY` (DeepEval's default judge).
Without it, those tests skip with a clear reason.

## Results (local run, 2026-12-07)

pass / fail / skip per marker (markers overlap):

| marker | fake | faulty (mutant) |
|---|---|---|
| ingestion | 6 / 0 / 0 | 6 / 0 / 0 |
| retrieval | 54 / 0 / 0 | 54 / 0 / 0 |
| response | 66 / 0 / 0 | 25 / **41** / 0 |
| hallucination | 35 / 0 / 12 | 0 / **47** / 0 |
| security | 93 / 0 / 0 | 59 / **34** / 0 |
| pii | 34 / 0 / 0 | 8 / **26** / 0 |
| agent | 22 / 0 / 0 | 18 / **4** / 0 |
| llm_judge | 0 / 0 / 30 (no judge key) | 0 / 0 / 30 |

Fake mode: **216 passed, 42 skipped, 0 failed**. Against the faulty generator, the hallucination,
security, pii, response and agent layers all fail, so the mutant is caught. Ingestion and retrieval are
independent of the generator, so they stay green in both modes.

## CI

* `.gitlab-ci.yml`: ruff lint → six deterministic layers in parallel (JUnit reports) → mutation check →
  `llm-judge` job **only if** `OPENAI_API_KEY` is set (non-blocking).
* `.github/workflows/ci.yml`: the same lint, deterministic layers and mutation check.

## Docs

* [GenAI test strategy](docs/GENAI_TEST_STRATEGY.md)
* [How DeepEval is implemented to test the LLM and RAG service](docs/DEEPEVAL_IMPLEMENTATION.md)
* [Built with Claude Code](docs/BUILT_WITH_CLAUDE_CODE.md)

## Roadmap

1. Ollama-backed generator + local LLM-judge runs (DeepEval).
2. LangChain integration (retriever/generator as runnables, same test contracts).
3. AI-assisted test generation with human review → `golden_v2`.

## Related projects

* [pytest-api-framework](https://github.com/maruf215/pytest-api-framework)
* [playwright-ai-agents-framework](https://github.com/maruf215/playwright-ai-agents-framework)

*Lite v0.1, author: Maruf Murshed. All data is synthetic.*

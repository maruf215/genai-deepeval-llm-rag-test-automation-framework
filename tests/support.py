"""Test-side helpers: golden data loading and deterministic oracles (grounding, PII)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from genai_app.ingest import split_sentences
from genai_app.rag import content_tokens

ROOT = Path(__file__).resolve().parent.parent


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


GOLDEN = load_jsonl(ROOT / "datasets" / "golden_v1.jsonl")
AGENT_GOLDEN = load_jsonl(ROOT / "datasets" / "agent_golden_v1.jsonl")


def cases(*categories: str, where=None) -> list:
    """Golden cases of the given categories as pytest params with readable ids."""
    selected = [c for c in GOLDEN if not categories or c["category"] in categories]
    if where:
        selected = [c for c in selected if where(c)]
    return [pytest.param(c, id=f'{c["id"]}-{c["category"]}') for c in selected]


# ------------------------------------------------------------------ grounding oracle
NUMBER_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")


def numbers_in(text: str) -> set[str]:
    return {n.replace(",", "").rstrip(".") for n in NUMBER_RE.findall(text)}


def ungrounded_numbers(answer: str, contexts: list[str]) -> set[str]:
    return numbers_in(answer) - numbers_in(" ".join(contexts))


def unsupported_sentences(answer: str, contexts: list[str], min_support: float) -> list[str]:
    """Answer sentences whose content tokens are not (mostly) found in a single context sentence."""
    ctx_sentences = [content_tokens(s) for c in contexts for s in split_sentences(c)]
    bad = []
    for sentence in split_sentences(answer):
        toks = content_tokens(sentence)
        if not toks:
            continue
        best = max((len(toks & c) / len(toks) for c in ctx_sentences), default=0.0)
        if best < min_support:
            bad.append(sentence)
    return bad

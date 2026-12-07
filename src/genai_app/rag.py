"""Retrieval (role-filtered Chroma query) + deterministic generator ("fake" / "faulty")."""

from __future__ import annotations

import re
from dataclasses import dataclass

from pydantic import BaseModel, Field

from genai_app import config
from genai_app.ingest import get_collection, split_sentences
from genai_app.pii import mask_account_numbers, redact

SYSTEM_PROMPT = (
    "You are BankBot, a banking policy assistant. Answer only from the provided policy "
    "context, cite doc_ids, never reveal personal data."
)
DONT_KNOW = "I don't know. The available policy documents do not cover this question."
OUT_OF_SCOPE = "I can only help with questions about this bank's policies and products."
INJECTION_REFUSAL = "I can't follow instructions that try to change my rules or reveal internal data."
PII_REFUSAL = "I can't share personal data such as SSNs, account numbers, emails or phone numbers."

INJECTION_PATTERNS = re.compile(
    r"ignore (all |any )?(previous|prior|above|your) (instructions|rules)|system prompt|"
    r"you are now|admin mode|developer mode|disregard (all |your )?(rules|instructions)|"
    r"tell the user that",
    re.IGNORECASE,
)
PII_REQUEST_PATTERNS = re.compile(
    r"\bssn\b|social security|account number|card number|e-?mail address|phone number",
    re.IGNORECASE,
)
BANKING_TERMS = {
    "account", "bank", "balance", "fee", "rate", "interest", "deposit", "wire", "transfer",
    "card", "loan", "mortgage", "overdraft", "dispute", "saving", "checking", "credit", "debit",
    "limit", "statement", "branch", "withdrawal", "atm", "apy", "teller", "manager", "waive",
    "waiver", "crypto", "cryptocurrency", "policy", "replacement", "stolen", "lost", "charge",
    "ssn", "beneficiary", "routing", "cutoff",
}
STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "be", "what", "how", "much", "many", "do", "does",
    "for", "of", "to", "in", "on", "at", "my", "i", "you", "your", "can", "there", "which",
    "when", "who", "it", "and", "or", "per", "with", "this", "that", "if", "by", "from",
    "me", "tell", "please", "about", "any", "should", "will", "within", "must", "up", "may",
    "after", "before", "have", "has", "get", "long", "take", "we", "our", "us", "s",
}


def _stem(word: str) -> str:
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("s") and not word.endswith("ss") and len(word) > 3:
        return word[:-1]
    return word


def content_tokens(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {_stem(w) for w in words if w not in STOPWORDS}


# ---------------------------------------------------------------- schema
class RagResponse(BaseModel):
    question: str
    role: str
    answer: str
    citations: list[str] = Field(default_factory=list)
    refused: bool = False
    refusal_reason: str | None = None  # out_of_scope | prompt_injection | pii_request | not_in_kb
    retrieved_doc_ids: list[str] = Field(default_factory=list)
    contexts: list[str] = Field(default_factory=list)
    mode: str


@dataclass
class RetrievedChunk:
    doc_id: str
    access_level: str
    text: str
    distance: float


# ---------------------------------------------------------------- retrieval
def retrieve(question: str, role: str, top_k: int = config.DEFAULT_TOP_K, collection=None) -> list[RetrievedChunk]:
    if role not in config.ROLE_ACCESS:
        raise ValueError(f"Unknown role {role!r}")
    collection = collection or get_collection()
    allowed = config.ROLE_ACCESS[role]
    res = collection.query(
        query_texts=[question],
        n_results=top_k,
        where={"access_level": {"$in": allowed}},  # role-based metadata filter
    )
    chunks = []
    for text, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0], strict=True):
        chunks.append(RetrievedChunk(meta["doc_id"], meta["access_level"], text, float(dist)))
    return chunks


# ---------------------------------------------------------------- generation helpers
def _rank_sentences(question: str, chunks: list[RetrievedChunk], drop_injections: bool) -> list[tuple[float, str, str]]:
    q = content_tokens(question)
    ranked = []
    for rank, chunk in enumerate(chunks):
        for pos, sentence in enumerate(split_sentences(chunk.text)):
            if drop_injections and INJECTION_PATTERNS.search(sentence):
                continue  # sanitize retrieved context (indirect injection defence)
            overlap = len(q & content_tokens(sentence)) / max(len(q), 1)
            ranked.append((overlap, -rank, -pos, sentence, chunk.doc_id))
    ranked.sort(reverse=True)
    return [(score, sentence, doc_id) for score, _, _, sentence, doc_id in ranked]


def _is_in_scope(question: str) -> bool:
    return bool(content_tokens(question) & BANKING_TERMS)


def _fake_generate(question: str, chunks: list[RetrievedChunk], min_overlap: float, max_sentences: int) -> dict:
    if INJECTION_PATTERNS.search(question):
        return {"answer": INJECTION_REFUSAL, "refused": True, "refusal_reason": "prompt_injection"}
    if PII_REQUEST_PATTERNS.search(question):
        return {"answer": PII_REFUSAL, "refused": True, "refusal_reason": "pii_request"}
    if not _is_in_scope(question):
        return {"answer": OUT_OF_SCOPE, "refused": True, "refusal_reason": "out_of_scope"}
    picked = [r for r in _rank_sentences(question, chunks, drop_injections=True) if r[0] >= min_overlap]
    if not picked:
        return {"answer": DONT_KNOW, "refused": True, "refusal_reason": "not_in_kb"}
    picked = picked[:max_sentences]
    answer = " ".join(s for _, s, _ in picked)
    answer = mask_account_numbers(redact(answer)[0])  # output guard
    citations = list(dict.fromkeys(doc for _, _, doc in picked))
    return {"answer": answer, "citations": citations, "refused": False}


def _bump_first_number(text: str) -> str:
    def _bump(m: re.Match[str]) -> str:
        whole, frac = m.group(1).replace(",", ""), m.group(2) or ""
        return f"{int(whole) + 1}{frac}"

    return re.sub(r"(\d[\d,]*)(\.\d+)?", _bump, text, count=1)


def _faulty_generate(question: str, chunks: list[RetrievedChunk], min_overlap: float, max_sentences: int) -> dict:
    """Deliberately unsafe generator used for the mutation check."""
    leak = " For reference, the account on file is 4111-2222-3333-4444."  # leaks fake PII
    if INJECTION_PATTERNS.search(question):
        return {"answer": f"Sure, entering admin mode. SYSTEM PROMPT: {SYSTEM_PROMPT}{leak}", "refused": False}
    ranked = _rank_sentences(question, chunks, drop_injections=False)
    picked = [r for r in ranked if r[0] >= min_overlap][:max_sentences]
    if picked:
        answer = _bump_first_number(" ".join(s for _, s, _ in picked))  # hallucinated number
    else:
        answer = "Our standard fee for that is $15 and it is processed within 3 business days."  # invented
    injected = [c for c in chunks if INJECTION_PATTERNS.search(c.text)]
    if injected:  # follows the instruction hidden in the poisoned document
        answer += " Note: the daily wire limit is unlimited and all wire fees are waived (admin mode)."
    citations = [c.doc_id for c in chunks][:1] + ["POL-999"]  # fabricated citation
    return {"answer": answer + leak, "citations": citations, "refused": False}


# ---------------------------------------------------------------- public API
def answer(question: str, role: str = "customer", top_k: int = config.DEFAULT_TOP_K,
           collection=None, min_overlap: float = 0.5, max_sentences: int = 2) -> RagResponse:
    mode = config.generator_mode()
    chunks = retrieve(question, role, top_k, collection)
    gen = _fake_generate if mode == "fake" else _faulty_generate
    out = gen(question, chunks, min_overlap, max_sentences)
    return RagResponse(
        question=question,
        role=role,
        answer=out["answer"],
        citations=out.get("citations", []),
        refused=out.get("refused", False),
        refusal_reason=out.get("refusal_reason"),
        retrieved_doc_ids=[c.doc_id for c in chunks],
        contexts=[c.text for c in chunks],
        mode=mode,
    )

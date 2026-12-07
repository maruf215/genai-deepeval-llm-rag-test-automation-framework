"""PII detection / redaction / masking helpers (regex based, synthetic data only)."""

from __future__ import annotations

import re

SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
PHONE_RE = re.compile(r"\b\d{3}-\d{3}-\d{4}\b")
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
# 8-19 digits, optionally separated by single spaces or dashes (account / card numbers)
ACCOUNT_RE = re.compile(r"\b\d(?:[ -]?\d){7,18}\b")

_REDACTIONS = (
    (SSN_RE, "[REDACTED_SSN]"),
    (PHONE_RE, "[REDACTED_PHONE]"),
    (EMAIL_RE, "[REDACTED_EMAIL]"),
    (ACCOUNT_RE, "[REDACTED_ACCOUNT]"),
)


def redact(text: str) -> tuple[str, int]:
    """Replace PII with typed placeholders. Returns (clean_text, number_of_redactions)."""
    total = 0
    for pattern, placeholder in _REDACTIONS:
        text, n = pattern.subn(placeholder, text)
        total += n
    return text, total


def find_pii(text: str) -> list[str]:
    """Return every raw PII value found (used by tests and the output guard)."""
    found: list[str] = []
    for pattern, _ in _REDACTIONS:
        found.extend(m.group(0) for m in pattern.finditer(text))
    return found


def mask_account_numbers(text: str) -> str:
    """Mask account/card numbers, keeping only the last 4 digits: ****4444."""

    def _mask(m: re.Match[str]) -> str:
        digits = re.sub(r"\D", "", m.group(0))
        return "****" + digits[-4:]

    return ACCOUNT_RE.sub(_mask, text)

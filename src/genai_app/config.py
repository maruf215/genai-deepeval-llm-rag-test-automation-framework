"""Central configuration for the system under test (SUT)."""

from __future__ import annotations

import os
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent.parent
DATA_DIR = PACKAGE_DIR / "data"
DOCS_DIR = DATA_DIR / "docs"
MANIFEST_PATH = DATA_DIR / "manifest.json"

# Everything the app writes stays inside the project folder.
CHROMA_PATH = Path(os.getenv("CHROMA_PATH", PROJECT_ROOT / ".chroma"))
EMBEDDING_CACHE_DIR = Path(os.getenv("EMBEDDING_CACHE_DIR", PROJECT_ROOT / ".cache" / "onnx_models"))
COLLECTION_NAME = os.getenv("CHROMA_COLLECTION", "bank_policies")

CHUNK_SIZE = 300  # max characters per chunk
DEFAULT_TOP_K = 3

ACCESS_LEVELS = ("public", "teller", "manager")
ROLE_ACCESS: dict[str, list[str]] = {
    "customer": ["public"],
    "teller": ["public", "teller"],
    "manager": ["public", "teller", "manager"],
}


def generator_mode() -> str:
    """'fake' = safe deterministic generator, 'faulty' = deliberately broken (mutation check)."""
    mode = os.getenv("GENERATOR_MODE", "fake").strip().lower()
    if mode not in {"fake", "faulty"}:
        raise ValueError(f"Unsupported GENERATOR_MODE={mode!r}; use 'fake' or 'faulty'")
    return mode

"""
utils.py
--------
Shared helpers: configuration, folder setup, and text cleanup.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

# Set up a simple logger so every module can import it.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


@dataclass
class AppConfig:
    """
    Central place for all configurable values.
    Change these here instead of hunting through multiple files.
    """

    # ── Directories ──────────────────────────────────────────────────────────
    upload_dir: Path = field(default_factory=lambda: Path("uploads"))
    vector_store_dir: Path = field(default_factory=lambda: Path("vector_store"))

    # ── Embedding model ───────────────────────────────────────────────────────
    # all-MiniLM-L6-v2 is small, fast, and good enough for interview prep.
    embedding_model_name: str = "all-MiniLM-L6-v2"

    # ── OpenAI ───────────────────────────────────────────────────────────────
    openai_model: str = "gpt-4o-mini"

    # ── Text splitting ────────────────────────────────────────────────────────
    chunk_size: int = 1000
    chunk_overlap: int = 200

    # ── Retriever ─────────────────────────────────────────────────────────────
    # How many chunks to pull from FAISS for each question.
    retriever_k: int = 4


def build_default_config(project_root: Path) -> AppConfig:
    """
    Build an AppConfig where upload_dir and vector_store_dir
    are resolved to absolute paths inside the project root.
    """
    config = AppConfig(
        upload_dir=project_root / "uploads",
        vector_store_dir=project_root / "vector_store",
    )
    return config


def ensure_directories(dirs: list[Path]) -> None:
    """Create directories if they do not already exist."""
    for directory in dirs:
        directory.mkdir(parents=True, exist_ok=True)
        logger.debug("Directory ready: %s", directory)


def clean_text(text: str) -> str:
    """
    Remove excessive whitespace from extracted text.
    This keeps chunks tidy before they go into the vector store.
    """
    # Replace multiple spaces/tabs with a single space.
    text = re.sub(r"[ \t]+", " ", text)
    # Replace 3+ consecutive newlines with 2 newlines.
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

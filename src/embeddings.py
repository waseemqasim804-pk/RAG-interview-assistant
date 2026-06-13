"""
embeddings.py
-------------
Wraps a Sentence Transformers model in a LangChain-compatible class.

LangChain expects an embeddings object with two methods:
    - embed_documents(texts)  → list of vectors (for storing chunks)
    - embed_query(text)       → single vector (for a user question)
"""

from __future__ import annotations

import logging
from typing import List

from langchain_core.embeddings import Embeddings
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


class SentenceTransformerEmbeddings(Embeddings):
    """
    A LangChain-compatible wrapper around sentence-transformers.

    Why not use LangChain's built-in HuggingFaceEmbeddings?
    This custom class keeps the dependency list small and makes it
    easy to swap the underlying model without changing other files.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        logger.info("Loading embedding model: %s", model_name)
        # SentenceTransformer downloads the model on first use.
        self._model = SentenceTransformer(model_name)
        logger.info("Embedding model loaded successfully.")

    # ── Required LangChain interface ──────────────────────────────────────────

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """
        Convert a list of text chunks into embedding vectors.
        Called when ingesting documents into FAISS.
        """
        vectors = self._model.encode(texts, show_progress_bar=False)
        # sentence-transformers returns numpy arrays; convert to plain Python lists
        # so they are JSON-serialisable and FAISS-compatible.
        return vectors.tolist()

    def embed_query(self, text: str) -> List[float]:
        """
        Convert a single user question into an embedding vector.
        Called at query time to find the most similar chunks.
        """
        vector = self._model.encode([text], show_progress_bar=False)
        return vector[0].tolist()

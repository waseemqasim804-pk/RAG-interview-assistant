"""
vector_database.py
------------------
Handles saving, loading, updating, and searching the FAISS vector store.

FAISS stores dense vectors on disk in two files:
    index.faiss  → the actual vector index
    index.pkl    → metadata (the original text chunks and their sources)

LangChain's FAISS wrapper manages both files for us.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from src.embeddings import SentenceTransformerEmbeddings

logger = logging.getLogger(__name__)

# LangChain saves the FAISS index under this name inside vector_store_dir.
INDEX_NAME = "index"


class VectorDatabase:
    """
    Thin wrapper around LangChain's FAISS vector store.

    Responsibilities:
        - Load an existing index from disk on startup (if one exists).
        - Add new document chunks to the index.
        - Save the updated index back to disk.
        - Run similarity searches for a query.
    """

    def __init__(
        self,
        embeddings: SentenceTransformerEmbeddings,
        vector_store_dir: Path,
    ) -> None:
        self._embeddings = embeddings
        self._vector_store_dir = vector_store_dir
        self._store: Optional[FAISS] = None  # None until at least one document is added

        # Try to load an existing index so documents persist between app restarts.
        self._try_load_existing_index()

    # ── Setup ─────────────────────────────────────────────────────────────────

    def _try_load_existing_index(self) -> None:
        """Load a previously saved FAISS index, if it exists."""
        index_file = self._vector_store_dir / f"{INDEX_NAME}.faiss"
        if index_file.exists():
            try:
                self._store = FAISS.load_local(
                    folder_path=str(self._vector_store_dir),
                    embeddings=self._embeddings,
                    index_name=INDEX_NAME,
                    allow_dangerous_deserialization=True,  # safe because we wrote this file ourselves
                )
                logger.info("Loaded existing FAISS index from %s", self._vector_store_dir)
            except Exception as exc:
                logger.warning("Could not load existing index: %s. Starting fresh.", exc)
                self._store = None

    # ── Public interface ──────────────────────────────────────────────────────

    @property
    def is_empty(self) -> bool:
        """True if no documents have been added yet."""
        return self._store is None

    def add_documents(self, documents: list[Document]) -> int:
        """
        Add a list of LangChain Document objects to the vector store.

        Returns the number of chunks actually added.
        """
        if not documents:
            logger.warning("add_documents called with an empty list.")
            return 0

        if self._store is None:
            # First time: create a brand-new FAISS index.
            self._store = FAISS.from_documents(documents, self._embeddings)
            logger.info("Created new FAISS index with %d chunks.", len(documents))
        else:
            # Add to the existing index so old documents are not lost.
            self._store.add_documents(documents)
            logger.info("Added %d chunks to existing FAISS index.", len(documents))

        self._save()
        return len(documents)

    def similarity_search(self, query: str, k: int = 4) -> list[Document]:
        """
        Return the k most similar chunks to the query.

        Returns an empty list if the store is empty.
        """
        if self._store is None:
            logger.warning("similarity_search called but the vector store is empty.")
            return []

        results = self._store.similarity_search(query, k=k)
        logger.info("Retrieved %d chunks for query.", len(results))
        return results

    def get_chunk_count(self) -> int:
        """Return the total number of chunks currently in the index."""
        if self._store is None:
            return 0
        # FAISS stores vectors in its internal index; ntotal gives the count.
        return self._store.index.ntotal

    # ── Persistence ───────────────────────────────────────────────────────────

    def _save(self) -> None:
        """Persist the index to disk so it survives app restarts."""
        if self._store is not None:
            self._store.save_local(
                folder_path=str(self._vector_store_dir),
                index_name=INDEX_NAME,
            )
            logger.info("FAISS index saved to %s", self._vector_store_dir)

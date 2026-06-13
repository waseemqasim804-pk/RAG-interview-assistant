"""
rag_pipeline.py
---------------
The main pipeline that connects every piece together:

    Upload Files → Load Text → Chunk → Embed → Store in FAISS
    User Question → Embed → Search FAISS → Send Context to OpenAI → Answer

This file is the only one that app.py needs to import.
"""

from __future__ import annotations

import logging
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from src.document_loader import load_document
from src.embeddings import SentenceTransformerEmbeddings
from src.utils import AppConfig, clean_text
from src.vector_database import VectorDatabase

# Load the OPENAI_API_KEY from the .env file as early as possible.
load_dotenv()

logger = logging.getLogger(__name__)


# ── Data classes returned to the UI ──────────────────────────────────────────

@dataclass
class IngestionResult:
    """What the UI gets back after processing uploaded files."""
    message: str
    saved_files: list[str] = field(default_factory=list)
    chunks_added: int = 0
    errors: list[str] = field(default_factory=list)


@dataclass
class RAGAnswer:
    """What the UI gets back after asking a question."""
    answer: str
    sources: list[dict] = field(default_factory=list)   # rows for the DataFrame table
    source_names: list[str] = field(default_factory=list)  # unique file names


# ── Pipeline ──────────────────────────────────────────────────────────────────

class InterviewRAGPipeline:
    """
    Coordinates document ingestion and question answering.

    Usage (from app.py):
        pipeline = InterviewRAGPipeline(config)
        pipeline.ingest_files(["/tmp/notes.pdf"])
        answer = pipeline.answer_question("What is overfitting?")
    """

    def __init__(self, config: AppConfig) -> None:
        self._config = config

        # Build the embedding model once; it is reused for every operation.
        self._embeddings = SentenceTransformerEmbeddings(config.embedding_model_name)

        # The vector database wraps FAISS and handles persistence.
        self._vector_db = VectorDatabase(
            embeddings=self._embeddings,
            vector_store_dir=config.vector_store_dir,
        )

        # Text splitter breaks large documents into overlapping chunks.
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

        # Check OpenAI key and set startup message.
        if os.getenv("OPENAI_API_KEY"):
            self.startup_message = "OpenAI API key found. Question answering is ready."
        else:
            self.startup_message = (
                "⚠️ OPENAI_API_KEY is missing. "
                "You can upload files, but question answering will not work "
                "until you add your key to the .env file."
            )

    # ── Ingestion ─────────────────────────────────────────────────────────────

    def ingest_files(self, file_paths: list[str]) -> IngestionResult:
        """
        Process a list of uploaded file paths:
            1. Copy each file to the uploads directory.
            2. Extract text.
            3. Split into chunks.
            4. Add chunks to FAISS.

        Parameters
        ----------
        file_paths : list[str]
            Temporary paths provided by Gradio after upload.
        """
        if not file_paths:
            return IngestionResult(message="No files were uploaded.")

        saved_files: list[str] = []
        errors: list[str] = []
        all_chunks: list[Document] = []

        for temp_path in file_paths:
            source_path = Path(temp_path)
            dest_path = self._config.upload_dir / source_path.name

            # ── Copy to uploads folder ────────────────────────────────────────
            try:
                shutil.copy2(source_path, dest_path)
                logger.info("Saved %s to uploads.", source_path.name)
            except Exception as exc:
                errors.append(f"Could not save {source_path.name}: {exc}")
                continue

            # ── Extract text ──────────────────────────────────────────────────
            try:
                raw_text = load_document(dest_path)
                text = clean_text(raw_text)
            except ValueError as exc:
                errors.append(str(exc))
                continue

            # ── Chunk the text ────────────────────────────────────────────────
            chunks = self._splitter.create_documents(
                texts=[text],
                metadatas=[{"source": source_path.name}],
            )

            if not chunks:
                errors.append(f"{source_path.name}: no text chunks were created.")
                continue

            all_chunks.extend(chunks)
            saved_files.append(source_path.name)
            logger.info("%s → %d chunks", source_path.name, len(chunks))

        # ── Add all chunks to FAISS in one call ───────────────────────────────
        chunks_added = 0
        if all_chunks:
            try:
                chunks_added = self._vector_db.add_documents(all_chunks)
            except Exception as exc:
                errors.append(f"Failed to add chunks to vector store: {exc}")

        # ── Build a summary message ───────────────────────────────────────────
        if saved_files:
            message = f"Successfully processed {len(saved_files)} file(s)."
        elif errors:
            message = "Processing failed. See errors below."
        else:
            message = "No files could be processed."

        return IngestionResult(
            message=message,
            saved_files=saved_files,
            chunks_added=chunks_added,
            errors=errors,
        )

    # ── Question Answering ────────────────────────────────────────────────────

    def answer_question(self, question: str) -> RAGAnswer:
        """
        Answer a question using the RAG pipeline:
            1. Retrieve relevant chunks from FAISS.
            2. Build a prompt with the chunks as context.
            3. Send the prompt to OpenAI.
            4. Return the answer and source details.
        """
        question = question.strip()

        if not question:
            return RAGAnswer(answer="Please enter a question.")

        if self._vector_db.is_empty:
            return RAGAnswer(
                answer="The knowledge base is empty. Please upload some documents first."
            )

        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            return RAGAnswer(
                answer="OPENAI_API_KEY is missing. Add it to your .env file and restart the app."
            )

        # ── Retrieve relevant chunks ──────────────────────────────────────────
        retrieved_docs = self._vector_db.similarity_search(
            query=question,
            k=self._config.retriever_k,
        )

        if not retrieved_docs:
            return RAGAnswer(answer="No relevant content found in the uploaded documents.")

        # ── Build context string ──────────────────────────────────────────────
        context_parts = []
        for i, doc in enumerate(retrieved_docs, start=1):
            source = doc.metadata.get("source", "unknown")
            context_parts.append(f"[Chunk {i} from {source}]\n{doc.page_content}")
        context = "\n\n".join(context_parts)

        # ── Build prompt ──────────────────────────────────────────────────────
        prompt = (
            "You are a helpful Data Science interview preparation assistant.\n"
            "Use ONLY the context below to answer the question.\n"
            "If the context does not contain enough information, say so clearly.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {question}\n\n"
            "Answer:"
        )

        # ── Call OpenAI ───────────────────────────────────────────────────────
        try:
            from openai import OpenAI  # imported here to avoid import errors when key is missing
            client = OpenAI(api_key=api_key)
            response = client.chat.completions.create(
                model=self._config.openai_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,  # low temperature = more factual answers
                max_tokens=1024,
            )
            answer_text = response.choices[0].message.content or "No answer returned."
        except Exception as exc:
            logger.error("OpenAI call failed: %s", exc)
            return RAGAnswer(answer=f"OpenAI error: {exc}")

        # ── Collect source metadata for the UI table ──────────────────────────
        sources_rows = []
        source_names_seen: list[str] = []

        for doc in retrieved_docs:
            source_name = doc.metadata.get("source", "unknown")
            snippet = doc.page_content[:300].replace("\n", " ")
            sources_rows.append(
                {"Source Document": source_name, "Retrieved Snippet": snippet}
            )
            if source_name not in source_names_seen:
                source_names_seen.append(source_name)

        return RAGAnswer(
            answer=answer_text,
            sources=sources_rows,
            source_names=source_names_seen,
        )

    # ── Status helpers ────────────────────────────────────────────────────────

    def get_vector_store_status_text(self) -> str:
        """Return a human-readable status string for the Gradio UI."""
        count = self._vector_db.get_chunk_count()
        if count == 0:
            return "Vector store is empty. Upload documents to populate it."
        return f"Vector store contains {count} chunk(s) ready for retrieval."

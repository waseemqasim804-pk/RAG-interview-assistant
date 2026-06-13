from __future__ import annotations

from pathlib import Path

import gradio as gr
import pandas as pd

from src.rag_pipeline import InterviewRAGPipeline, IngestionResult, RAGAnswer
from src.utils import AppConfig, build_default_config, ensure_directories


def create_pipeline() -> tuple[InterviewRAGPipeline, AppConfig]:
    """
    Create the main RAG pipeline and make sure required folders exist.

    Keeping this logic in a small helper makes the top-level file easier to read.
    """
    config = build_default_config(project_root=Path(__file__).resolve().parent)
    ensure_directories([config.upload_dir, config.vector_store_dir])
    pipeline = InterviewRAGPipeline(config=config)
    return pipeline, config


PIPELINE, CONFIG = create_pipeline()


def empty_sources_table() -> pd.DataFrame:
    """Return an empty table with the exact columns we want to show in the UI."""
    return pd.DataFrame(columns=["Source Document", "Retrieved Snippet"])


def format_upload_result(result: IngestionResult) -> str:
    """
    Turn the ingestion result into beginner-friendly Markdown for Gradio.

    We keep the message human-readable instead of dumping raw Python objects.
    """
    sections: list[str] = ["### Upload Status", result.message]

    if result.saved_files:
        file_lines = "\n".join(f"- {file_name}" for file_name in result.saved_files)
        sections.append(f"Processed files:\n{file_lines}")

    if result.chunks_added > 0:
        sections.append(f"Added **{result.chunks_added}** text chunks to FAISS.")

    if result.errors:
        error_lines = "\n".join(f"- {error}" for error in result.errors)
        sections.append(f"Issues found:\n{error_lines}")

    if not result.saved_files and not result.errors:
        sections.append("No files were processed.")

    return "\n\n".join(sections)


def format_source_names(answer: RAGAnswer) -> str:
    """Show unique source names as a small bullet list."""
    if not answer.source_names:
        return "No source documents to show yet."

    source_lines = "\n".join(f"- {source_name}" for source_name in answer.source_names)
    return source_lines


def process_documents(file_paths: list[str] | None) -> tuple[str, str, str]:
    """
    Handle the document upload workflow.

    Gradio gives us a list of file paths when `type="filepath"` is used.
    """
    result = PIPELINE.ingest_files(file_paths or [])

    if result.saved_files:
        processed_files = ", ".join(result.saved_files)
    else:
        processed_files = "No files have been processed yet."

    return (
        format_upload_result(result),
        processed_files,
        PIPELINE.get_vector_store_status_text(),
    )


def answer_question(question: str) -> tuple[str, str, pd.DataFrame]:
    """Run retrieval + answer generation and return data ready for the UI."""
    answer = PIPELINE.answer_question(question)

    if answer.sources:
        sources_table = pd.DataFrame(answer.sources)
    else:
        sources_table = empty_sources_table()

    return answer.answer, format_source_names(answer), sources_table


def build_interface() -> gr.Blocks:
    """Create the Gradio application."""
    with gr.Blocks(title="Beginner-Friendly RAG Interview Assistant") as demo:
        gr.Markdown(
            """
            # Data Science and Machine Learning Interview RAG Assistant

            Upload your interview notes, PDFs, resumes, study guides, or CSV cheat sheets.
            The app will chunk the text, create embeddings, store them in FAISS, and let you
            ask questions grounded in your uploaded material.
            """
        )

        gr.Markdown(
            f"""
            **Startup Note:** {PIPELINE.startup_message}

            **Current Vector Store Status:** {PIPELINE.get_vector_store_status_text()}
            """
        )

        with gr.Group():
            gr.Markdown("## 1. Document Upload")
            file_input = gr.Files(
                label="Upload TXT, PDF, CSV, or DOCX files",
                file_count="multiple",
                file_types=[".txt", ".pdf", ".csv", ".docx"],
                type="filepath",
            )
            process_button = gr.Button("Process Documents", variant="primary")
            upload_status = gr.Markdown("No documents processed yet.")
            file_names = gr.Textbox(
                label="Processed File Names",
                value="No files have been processed yet.",
                interactive=False,
            )
            knowledge_base_status = gr.Textbox(
                label="Vector Store Status",
                value=PIPELINE.get_vector_store_status_text(),
                interactive=False,
            )

        with gr.Group():
            gr.Markdown("## 2. Question Answering")
            question_box = gr.Textbox(
                label="Ask a question about the uploaded documents",
                placeholder="Example: What are the key assumptions behind linear regression?",
                lines=4,
            )
            ask_button = gr.Button("Submit Question", variant="primary")
            answer_output = gr.Textbox(
                label="Answer",
                lines=10,
                interactive=False,
            )

        with gr.Group():
            gr.Markdown("## 3. Sources")
            source_names_output = gr.Markdown("No sources yet.")
            sources_table = gr.Dataframe(
                headers=["Source Document", "Retrieved Snippet"],
                value=empty_sources_table(),
                interactive=False,
                wrap=True,
                label="Retrieved Chunks",
            )

        process_button.click(
            fn=process_documents,
            inputs=file_input,
            outputs=[upload_status, file_names, knowledge_base_status],
        )

        ask_button.click(
            fn=answer_question,
            inputs=question_box,
            outputs=[answer_output, source_names_output, sources_table],
        )

        question_box.submit(
            fn=answer_question,
            inputs=question_box,
            outputs=[answer_output, source_names_output, sources_table],
        )

        gr.Examples(
            examples=[
                ["What is overfitting and how can it be reduced?"],
                ["Which evaluation metrics are mentioned for classification problems?"],
                ["What does the document say about feature engineering?"],
            ],
            inputs=question_box,
        )

    return demo


if __name__ == "__main__":
    app = build_interface()
    app.queue()
    app.launch()

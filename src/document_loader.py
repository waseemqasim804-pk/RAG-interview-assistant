"""
document_loader.py
------------------
Loads TXT, PDF, CSV, and DOCX files and returns plain text.

Each loader function follows the same pattern:
    - Takes a file path (str or Path)
    - Returns a single string of extracted text
    - Raises ValueError with a helpful message if something goes wrong
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


# ── Individual loaders ────────────────────────────────────────────────────────

def load_txt(file_path: Path) -> str:
    """Read a plain-text file and return its contents."""
    try:
        return file_path.read_text(encoding="utf-8", errors="replace")
    except Exception as exc:
        raise ValueError(f"Could not read TXT file {file_path.name}: {exc}") from exc


def load_pdf(file_path: Path) -> str:
    """Extract text from every page of a PDF using pypdf."""
    try:
        from pypdf import PdfReader  # imported here so the rest of the app works even if pypdf is missing
    except ImportError as exc:
        raise ValueError("pypdf is not installed. Run: pip install pypdf") from exc

    try:
        reader = PdfReader(str(file_path))
        pages_text = []
        for page in reader.pages:
            page_text = page.extract_text() or ""
            pages_text.append(page_text)
        return "\n".join(pages_text)
    except Exception as exc:
        raise ValueError(f"Could not read PDF file {file_path.name}: {exc}") from exc


def load_csv(file_path: Path) -> str:
    """
    Convert a CSV file to plain text.
    Each row becomes a line of comma-separated values.
    This keeps the content readable when chunked later.
    """
    try:
        rows: list[str] = []
        with file_path.open(newline="", encoding="utf-8", errors="replace") as fh:
            reader = csv.reader(fh)
            for row in reader:
                rows.append(", ".join(row))
        return "\n".join(rows)
    except Exception as exc:
        raise ValueError(f"Could not read CSV file {file_path.name}: {exc}") from exc


def load_docx(file_path: Path) -> str:
    """Extract paragraph text from a Word document using python-docx."""
    try:
        from docx import Document  # type: ignore
    except ImportError as exc:
        raise ValueError("python-docx is not installed. Run: pip install python-docx") from exc

    try:
        doc = Document(str(file_path))
        paragraphs = [para.text for para in doc.paragraphs if para.text.strip()]
        return "\n".join(paragraphs)
    except Exception as exc:
        raise ValueError(f"Could not read DOCX file {file_path.name}: {exc}") from exc


# ── Dispatch ──────────────────────────────────────────────────────────────────

# Map file extensions to loader functions.
_LOADERS = {
    ".txt": load_txt,
    ".pdf": load_pdf,
    ".csv": load_csv,
    ".docx": load_docx,
}


def load_document(file_path: str | Path) -> str:
    """
    Load a document from disk and return its text content.

    Parameters
    ----------
    file_path : str | Path
        Absolute or relative path to the file.

    Returns
    -------
    str
        Extracted plain text.

    Raises
    ------
    ValueError
        If the file type is unsupported or the file cannot be read.
    """
    path = Path(file_path)

    if not path.exists():
        raise ValueError(f"File not found: {path}")

    extension = path.suffix.lower()
    loader = _LOADERS.get(extension)

    if loader is None:
        supported = ", ".join(_LOADERS.keys())
        raise ValueError(
            f"Unsupported file type '{extension}'. Supported types: {supported}"
        )

    logger.info("Loading %s (%s)", path.name, extension)
    text = loader(path)

    if not text.strip():
        raise ValueError(f"No text could be extracted from {path.name}. The file may be empty or image-based.")

    return text

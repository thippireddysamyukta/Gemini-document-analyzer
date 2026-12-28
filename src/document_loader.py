"""Document and dataset loading utilities for PDF, DOCX, TXT, MD, CSV, and Excel files."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import BinaryIO

import pandas as pd

SUPPORTED_TEXT_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}
SUPPORTED_TABULAR_EXTENSIONS = {".csv", ".xlsx", ".xls"}
SUPPORTED_EXTENSIONS = SUPPORTED_TEXT_EXTENSIONS | SUPPORTED_TABULAR_EXTENSIONS


@dataclass
class LoadedContent:
    """Normalized representation of an uploaded or local file."""

    filename: str
    file_type: str  # "tabular" or "text"
    extension: str
    size_bytes: int
    text: str = ""
    dataframe: pd.DataFrame | None = None
    page_count: int | None = None


def _read_bytes(source: BinaryIO | bytes | str | Path) -> tuple[bytes, str]:
    """Read raw bytes and infer a filename from a path, bytes, or file-like object."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        return path.read_bytes(), path.name
    if isinstance(source, bytes):
        return source, "uploaded_document"
    raw = source.read()
    name = getattr(source, "name", "uploaded_document")
    return raw, Path(name).name


def _extract_pdf_text(raw: bytes) -> tuple[str, int]:
    from pypdf import PdfReader

    reader = PdfReader(BytesIO(raw))
    pages: list[str] = []
    for page in reader.pages:
        page_text = page.extract_text() or ""
        if page_text.strip():
            pages.append(page_text.strip())
    return "\n\n".join(pages), len(reader.pages)


def _extract_docx_text(raw: bytes) -> str:
    from docx import Document

    document = Document(BytesIO(raw))
    paragraphs = [p.text.strip() for p in document.paragraphs if p.text.strip()]
    return "\n\n".join(paragraphs)


def _load_tabular(raw: bytes, ext: str) -> pd.DataFrame:
    buffer = BytesIO(raw)
    if ext == ".csv":
        try:
            return pd.read_csv(buffer)
        except UnicodeDecodeError:
            buffer.seek(0)
            return pd.read_csv(buffer, encoding="latin-1")
    return pd.read_excel(buffer)


def load_file(source: BinaryIO | bytes | str | Path, filename: str | None = None) -> LoadedContent:
    """Load a supported document or tabular dataset into a LoadedContent object."""
    raw, inferred_name = _read_bytes(source)
    final_name = filename or inferred_name
    ext = Path(final_name).suffix.lower()

    if ext not in SUPPORTED_EXTENSIONS:
        allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(f"Unsupported file type '{ext}'. Supported formats: {allowed}")

    if ext in SUPPORTED_TABULAR_EXTENSIONS:
        df = _load_tabular(raw, ext)
        return LoadedContent(
            filename=final_name,
            file_type="tabular",
            extension=ext,
            size_bytes=len(raw),
            dataframe=df,
        )

    page_count: int | None = None
    if ext == ".pdf":
        text, page_count = _extract_pdf_text(raw)
    elif ext == ".docx":
        text = _extract_docx_text(raw)
    else:
        text = raw.decode("utf-8", errors="replace")

    return LoadedContent(
        filename=final_name,
        file_type="text",
        extension=ext,
        size_bytes=len(raw),
        text=text.strip(),
        page_count=page_count,
    )

"""Extract searchable plain text from every V1 document format."""
from __future__ import annotations

import csv
import email
from pathlib import Path


class TextExtractionError(Exception):
    """Raised when a document cannot be parsed or yields no text."""


def extract_text(file_path: Path, fmt: str) -> str:
    """Return searchable plain text from *file_path* based on its format."""
    fmt = fmt.lower().strip()
    if fmt in {"md", "txt"}:
        text = _extract_plaintext(file_path)
    elif fmt == "eml":
        text = _extract_eml(file_path)
    elif fmt == "csv":
        text = _extract_csv(file_path)
    elif fmt in {"json", "yaml", "yml"}:
        text = _extract_plaintext(file_path)
    elif fmt == "xlsx":
        text = _extract_xlsx(file_path)
    elif fmt == "docx":
        text = _extract_docx(file_path)
    elif fmt == "pdf":
        text = _extract_pdf(file_path)
    else:
        raise TextExtractionError(f"unsupported format: {fmt!r} for {file_path}")

    if not text.strip():
        raise TextExtractionError(f"no text extracted from {file_path}")
    return text


def _extract_plaintext(file_path: Path) -> str:
    return file_path.read_text(encoding="utf-8", errors="replace")


def _extract_eml(file_path: Path) -> str:
    msg = email.message_from_bytes(file_path.read_bytes())
    parts: list[str] = []
    for header in ["From", "To", "Subject", "Date"]:
        value = msg.get(header)
        if value:
            parts.append(f"{header}: {value}")
    if msg.is_multipart():
        for part in msg.walk():
            if part.get_content_type() == "text/plain":
                payload = part.get_payload(decode=True)
                if payload:
                    parts.append(payload.decode("utf-8", errors="replace"))
    else:
        payload = msg.get_payload(decode=True)
        if payload:
            parts.append(payload.decode("utf-8", errors="replace"))
    return "\n".join(parts)


def _extract_csv(file_path: Path) -> str:
    text = file_path.read_text(encoding="utf-8", errors="replace")
    try:
        rows = list(csv.reader(text.splitlines()))
    except csv.Error as exc:
        raise TextExtractionError(f"failed to parse CSV {file_path}: {exc}") from exc
    return "\n".join(" ".join(row) for row in rows)


def _extract_xlsx(file_path: Path) -> str:
    try:
        from openpyxl import load_workbook
    except ImportError as exc:
        raise TextExtractionError("openpyxl is required for .xlsx extraction") from exc
    try:
        wb = load_workbook(file_path, data_only=True, read_only=True)
    except Exception as exc:
        raise TextExtractionError(f"failed to open xlsx {file_path}: {exc}") from exc
    cells: list[str] = []
    for sheet in wb.worksheets:
        for row in sheet.iter_rows(values_only=True):
            for value in row:
                if value is not None:
                    cells.append(str(value))
    return "\n".join(cells)


def _extract_docx(file_path: Path) -> str:
    try:
        from docx import Document
    except ImportError as exc:
        raise TextExtractionError("python-docx is required for .docx extraction") from exc
    try:
        doc = Document(str(file_path))
    except Exception as exc:
        raise TextExtractionError(f"failed to open docx {file_path}: {exc}") from exc
    paragraphs = [p.text for p in doc.paragraphs]
    table_texts: list[str] = []
    for table in doc.tables:
        for row in table.rows:
            table_texts.append(" ".join(cell.text for cell in row.cells))
    return "\n".join(paragraphs + table_texts)


def _extract_pdf(file_path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise TextExtractionError("pypdf is required for .pdf extraction") from exc
    try:
        reader = PdfReader(str(file_path))
    except Exception as exc:
        raise TextExtractionError(f"failed to open pdf {file_path}: {exc}") from exc
    pages: list[str] = []
    for i, page in enumerate(reader.pages):
        try:
            pages.append(page.extract_text() or "")
        except Exception as exc:
            raise TextExtractionError(f"failed to extract pdf page {i} of {file_path}: {exc}") from exc
    return "\n".join(pages)

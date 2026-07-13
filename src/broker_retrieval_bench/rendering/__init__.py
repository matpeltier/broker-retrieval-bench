"""Format-based render dispatch."""
from __future__ import annotations

from pathlib import Path

from broker_retrieval_bench.models import Document, DocumentFormat
from broker_retrieval_bench.rendering import text as _text
from broker_retrieval_bench.rendering.docx import write_docx
from broker_retrieval_bench.rendering.pdf import write_pdf
from broker_retrieval_bench.rendering.xlsx import write_csv, write_xlsx


def render(path: Path, doc: Document) -> None:
    fmt = doc.format
    if fmt == DocumentFormat.PDF:
        write_pdf(path, doc)
    elif fmt == DocumentFormat.DOCX:
        write_docx(path, doc)
    elif fmt == DocumentFormat.XLSX:
        write_xlsx(path, doc)
    elif fmt == DocumentFormat.CSV:
        write_csv(path, doc)
    elif fmt == DocumentFormat.JSON:
        _text.write_json(path, doc)
    elif fmt == DocumentFormat.YAML:
        _text.write_yaml(path, doc)
    elif fmt == DocumentFormat.EML:
        _text.write_eml(path, doc)
    else:  # MD / plain text
        _text.write_text(path, doc)

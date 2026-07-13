"""python-docx renderer."""
from __future__ import annotations

import json
from pathlib import Path

from docx import Document as DocxDocument

from broker_retrieval_bench.models import Document


def write_docx(path: Path, doc: Document) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    d = DocxDocument()
    text = doc.text
    if text is None:
        text = json.dumps(doc.payload or {}, indent=2, default=str)
    for line in text.splitlines() or [""]:
        d.add_paragraph(line)
    d.save(str(path))

"""reportlab-based PDF renderer (text-selectable)."""
from __future__ import annotations

import json
from pathlib import Path

from reportlab.lib.pagesizes import LETTER
from reportlab.pdfgen import canvas

from broker_retrieval_bench.models import Document


def write_pdf(path: Path, doc: Document) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = doc.text
    if text is None:
        text = json.dumps(doc.payload or {}, indent=2, default=str)
    c = canvas.Canvas(str(path), pagesize=LETTER)
    width, height = LETTER
    y = height - 50
    c.setFont("Helvetica", 10)
    for line in text.splitlines() or [""]:
        if y < 50:
            c.showPage(); c.setFont("Helvetica", 10); y = height - 50
        c.drawString(50, y, line[:110])
        y -= 14
    c.showPage()
    c.save()

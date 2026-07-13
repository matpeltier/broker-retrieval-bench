"""Tests for per-format text extraction."""
from __future__ import annotations

import csv
import email.message
import json
from pathlib import Path

import pytest
import yaml

from broker_retrieval_bench.indexing.text_extract import TextExtractionError, extract_text

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "text"


def _ensure_text_fixtures() -> Path:
    """Generate tiny real files for extraction tests."""
    FIXTURES.mkdir(parents=True, exist_ok=True)

    (FIXTURES / "sample.md").write_text("# Sample\nAcme Ltd policy 2026.\n")
    (FIXTURES / "sample.txt").write_text("Plain text about Acme Ltd.")

    csv_path = FIXTURES / "sample.csv"
    with csv_path.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["client", "revenue"])
        writer.writerow(["Acme Ltd", "5000000"])

    eml = email.message.EmailMessage()
    eml["From"] = "broker@example.com"
    eml["To"] = "underwriting@example.com"
    eml["Subject"] = "Acme Ltd renewal 2026"
    eml.set_content("Please find the renewal for Acme Ltd attached.")
    (FIXTURES / "sample.eml").write_bytes(eml.as_bytes())

    (FIXTURES / "sample.json").write_text(json.dumps({"client": "Acme Ltd", "year": 2026}))
    (FIXTURES / "sample.yaml").write_text(yaml.safe_dump({"client": "Acme Ltd", "year": 2026}))

    xlsx_path = FIXTURES / "sample.xlsx"
    from openpyxl import Workbook

    wb = Workbook()
    ws = wb.active
    ws.title = "Clients"
    ws.append(["Client", "Revenue"])
    ws.append(["Acme Ltd", 5_000_000])
    wb.save(str(xlsx_path))

    docx_path = FIXTURES / "sample.docx"
    from docx import Document as DocxDocument

    doc = DocxDocument()
    doc.add_paragraph("Acme Ltd questionnaire 2026.")
    table = doc.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Client"
    table.cell(0, 1).text = "Acme Ltd"
    doc.save(str(docx_path))

    pdf_path = FIXTURES / "sample.pdf"
    from reportlab.pdfgen import canvas

    c = canvas.Canvas(str(pdf_path))
    c.drawString(72, 720, "Acme Ltd E&O policy 2026.")
    c.save()

    return FIXTURES


@pytest.fixture(scope="session", autouse=True)
def _text_fixtures() -> Path:
    return _ensure_text_fixtures()


def test_extract_md():
    text = extract_text(FIXTURES / "sample.md", "md")
    assert "Acme Ltd" in text


def test_extract_txt():
    text = extract_text(FIXTURES / "sample.txt", "txt")
    assert "Acme Ltd" in text


def test_extract_csv():
    text = extract_text(FIXTURES / "sample.csv", "csv")
    assert "Acme Ltd" in text
    assert "5000000" in text


def test_extract_eml():
    text = extract_text(FIXTURES / "sample.eml", "eml")
    assert "Acme Ltd" in text
    assert "broker@example.com" in text


def test_extract_json():
    text = extract_text(FIXTURES / "sample.json", "json")
    assert "Acme Ltd" in text


def test_extract_yaml():
    text = extract_text(FIXTURES / "sample.yaml", "yaml")
    assert "Acme Ltd" in text


def test_extract_xlsx():
    text = extract_text(FIXTURES / "sample.xlsx", "xlsx")
    assert "Acme Ltd" in text
    assert "5000000" in text


def test_extract_docx():
    text = extract_text(FIXTURES / "sample.docx", "docx")
    assert "Acme Ltd" in text


def test_extract_pdf():
    text = extract_text(FIXTURES / "sample.pdf", "pdf")
    assert "Acme Ltd" in text


def test_extract_unsupported_raises():
    with pytest.raises(TextExtractionError):
        extract_text(FIXTURES / "sample.md", "png")


def test_extract_empty_raises(tmp_path: Path):
    empty = tmp_path / "empty.txt"
    empty.write_text("")
    with pytest.raises(TextExtractionError):
        extract_text(empty, "txt")

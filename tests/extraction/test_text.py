import json
from email.message import EmailMessage
from pathlib import Path

import pytest

from broker_retrieval_bench.extraction.text import ExtractionError, extract_text


def test_extract_md(tmp_path: Path) -> None:
    path = tmp_path / "note.md"
    path.write_text("# Heading\n\nSome body text.", encoding="utf-8")
    assert extract_text(path) == "# Heading\n\nSome body text."


def test_extract_txt(tmp_path: Path) -> None:
    path = tmp_path / "note.txt"
    path.write_text("Plain text content.", encoding="utf-8")
    assert extract_text(path) == "Plain text content."


def test_extract_csv(tmp_path: Path) -> None:
    path = tmp_path / "data.csv"
    path.write_text("a,b,c\n1,2,3\n", encoding="utf-8")
    text = extract_text(path)
    assert "a, b, c" in text
    assert "1, 2, 3" in text


def test_extract_json(tmp_path: Path) -> None:
    path = tmp_path / "data.json"
    path.write_text(json.dumps({"key": "value"}), encoding="utf-8")
    text = extract_text(path)
    assert '"key": "value"' in text


def test_extract_yaml(tmp_path: Path) -> None:
    path = tmp_path / "data.yaml"
    path.write_text("foo: bar\nitems:\n  - one\n  - two\n", encoding="utf-8")
    text = extract_text(path)
    assert "foo: bar" in text


def test_extract_eml_plain_text(tmp_path: Path) -> None:
    msg = EmailMessage()
    msg["Subject"] = "Test"
    msg["From"] = "sender@example.com"
    msg["To"] = "recipient@example.com"
    msg.set_content("This is the plain-text body.")
    path = tmp_path / "email.eml"
    path.write_bytes(msg.as_bytes())

    text = extract_text(path)
    assert "This is the plain-text body." in text


def test_extract_eml_html_fallback(tmp_path: Path) -> None:
    msg = EmailMessage()
    msg["Subject"] = "Test"
    msg["From"] = "sender@example.com"
    msg["To"] = "recipient@example.com"
    msg.add_alternative(
        "<html><body><p>HTML body content</p></body></html>",
        subtype="html",
    )
    path = tmp_path / "email.eml"
    path.write_bytes(msg.as_bytes())

    text = extract_text(path)
    assert "HTML body content" in text


def test_unknown_extension_raises(tmp_path: Path) -> None:
    path = tmp_path / "data.xyz"
    path.write_text("content", encoding="utf-8")
    with pytest.raises(ExtractionError) as exc:
        extract_text(path)
    assert "Unsupported file format" in str(exc.value)


def test_missing_file_raises(tmp_path: Path) -> None:
    path = tmp_path / "missing.txt"
    with pytest.raises(ExtractionError) as exc:
        extract_text(path)
    assert "File not found" in str(exc.value)


def test_blank_line_collapsing(tmp_path: Path) -> None:
    path = tmp_path / "gaps.txt"
    path.write_text("line1\n\n\n\n\nline2", encoding="utf-8")
    text = extract_text(path)
    assert text == "line1\n\nline2"


def test_docx_not_supported(tmp_path: Path) -> None:
    path = tmp_path / "doc.docx"
    path.write_text("not a real docx", encoding="utf-8")
    with pytest.raises(ExtractionError) as exc:
        extract_text(path)
    assert "not supported in Phase A" in str(exc.value)


def test_pdf_not_supported(tmp_path: Path) -> None:
    path = tmp_path / "doc.pdf"
    path.write_text("not a real pdf", encoding="utf-8")
    with pytest.raises(ExtractionError) as exc:
        extract_text(path)
    assert "not supported in Phase A" in str(exc.value)

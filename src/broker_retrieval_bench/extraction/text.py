"""Shared document text extractor.

Supports plain text, email, CSV, JSON, YAML and Excel files. Binary office
formats (.docx, .pdf) are intentionally left unsupported in Phase A.
"""
from __future__ import annotations

import csv
import json
import os
import re
from email import message_from_binary_file
from email.message import EmailMessage
from email.policy import default as default_email_policy
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from openpyxl import load_workbook


class ExtractionError(Exception):
    """Raised when a document cannot be extracted or is unsupported."""


class _HTMLStripper(HTMLParser):
    """Collect visible text from HTML, dropping tags."""

    def __init__(self) -> None:
        super().__init__()
        self._parts: list[str] = []

    def handle_data(self, data: str) -> None:
        self._parts.append(data)

    def get_text(self) -> str:
        return "".join(self._parts)


def _collapse_blank_lines(text: str) -> str:
    """Collapse runs of three or more newlines to two newlines."""
    return re.sub(r"\n{3,}", "\n\n", text)


def _read_plaintext(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ExtractionError(f"Could not decode {path} as UTF-8") from exc


def _extract_email(path: Path) -> str:
    try:
        with path.open("rb") as fh:
            msg: EmailMessage = message_from_binary_file(
                fh, policy=default_email_policy
            )
    except OSError as exc:
        raise ExtractionError(f"Could not read email file {path}") from exc

    plain_part = msg.get_body(preferencelist=("plain",))
    if plain_part is not None:
        payload = plain_part.get_payload(decode=True)
        charset = plain_part.get_content_charset() or "utf-8"
        try:
            return payload.decode(charset, errors="replace") if payload else ""
        except LookupError:
            return payload.decode("utf-8", errors="replace") if payload else ""

    html_part = msg.get_body(preferencelist=("html",))
    if html_part is not None:
        payload = html_part.get_payload(decode=True)
        charset = html_part.get_content_charset() or "utf-8"
        try:
            html = payload.decode(charset, errors="replace") if payload else ""
        except LookupError:
            html = payload.decode("utf-8", errors="replace") if payload else ""
        stripper = _HTMLStripper()
        stripper.feed(html)
        return stripper.get_text()

    return ""


def _extract_csv(path: Path) -> str:
    try:
        with path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.reader(fh)
            rows = [", ".join(cell.strip() for cell in row) for row in reader]
        return "\n".join(rows)
    except OSError as exc:
        raise ExtractionError(f"Could not read CSV file {path}") from exc


def _pretty_print_json(path: Path) -> str:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return json.dumps(data, indent=2, ensure_ascii=False)
    except json.JSONDecodeError as exc:
        raise ExtractionError(f"Invalid JSON in {path}") from exc


def _pretty_print_yaml(path: Path) -> str:
    try:
        import yaml

        text = path.read_text(encoding="utf-8")
        data = yaml.safe_load(text)
        return yaml.safe_dump(data, default_flow_style=False, sort_keys=False)
    except Exception as exc:
        raise ExtractionError(f"Could not parse YAML file {path}") from exc


def _extract_xlsx(path: Path) -> str:
    try:
        workbook = load_workbook(path, data_only=True, read_only=True)
    except Exception as exc:
        raise ExtractionError(f"Could not open Excel file {path}") from exc

    parts: list[str] = []
    try:
        for sheet in workbook.worksheets:
            rows: list[list[Any]] = []
            for row in sheet.iter_rows(values_only=True):
                rows.append([cell if cell is not None else "" for cell in row])
            if rows:
                parts.append(f"Sheet: {sheet.title}")
                for row in rows:
                    parts.append(", ".join(str(cell) for cell in row))
    finally:
        workbook.close()

    return "\n".join(parts)


def extract_text(path: str | os.PathLike) -> str:
    """Extract plain text from a document file.

    Args:
        path: Filesystem path to the document.

    Returns:
        Extracted text as a single string with collapsed blank lines.

    Raises:
        ExtractionError: If the file is missing, unreadable, unsupported, or
            cannot be parsed.
    """
    path = Path(path)

    if not path.exists():
        raise ExtractionError(f"File not found: {path}")
    if not path.is_file():
        raise ExtractionError(f"Not a file: {path}")

    ext = path.suffix.lower()

    if ext in {".md", ".txt"}:
        text = _read_plaintext(path)
    elif ext == ".eml":
        text = _extract_email(path)
    elif ext == ".csv":
        text = _extract_csv(path)
    elif ext == ".json":
        text = _pretty_print_json(path)
    elif ext in {".yaml", ".yml"}:
        text = _pretty_print_yaml(path)
    elif ext == ".xlsx":
        text = _extract_xlsx(path)
    elif ext in {".docx", ".pdf"}:
        raise ExtractionError(
            f"{ext.upper()} extraction is not supported in Phase A: {path}"
        )
    else:
        raise ExtractionError(f"Unsupported file format '{ext}': {path}")

    return _collapse_blank_lines(text)

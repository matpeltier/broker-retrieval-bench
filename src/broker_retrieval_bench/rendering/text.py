"""Text and structured-text renderers."""
from __future__ import annotations

import json
from pathlib import Path

import yaml

from broker_retrieval_bench.models import Document


def write_text(path: Path, doc: Document) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(doc.text or doc.content_summary or "")


def write_eml(path: Path, doc: Document) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = doc.text or doc.content_summary or ""
    headers = (
        f"From: synthetic@broker.example.com\n"
        f"Subject: {doc.content_summary or doc.document_id}\n"
        f"Content-Type: text/plain\n\n"
    )
    path.write_text(headers + body)


def write_json(path: Path, doc: Document) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc.payload or {}, indent=2, default=str))


def write_yaml(path: Path, doc: Document) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(doc.payload or {}, sort_keys=False))

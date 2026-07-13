"""openpyxl XLSX renderer + stdlib CSV renderer."""
from __future__ import annotations

import csv
import json
from pathlib import Path

from openpyxl import Workbook

from broker_retrieval_bench.models import Document


def _rows(doc: Document) -> list[dict]:
    payload = doc.payload or {}
    rows = payload.get("rows")
    if isinstance(rows, list):
        return rows
    return [{k: v} for k, v in payload.items()] if payload else []


def write_xlsx(path: Path, doc: Document) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    wb = Workbook()
    ws = wb.active
    rows = _rows(doc)
    if rows:
        headers = list(rows[0].keys())
        ws.append(headers)
        for r in rows:
            ws.append([r.get(h, "") for h in headers])
    else:
        ws.append(["(empty)"])
    wb.save(str(path))


def write_csv(path: Path, doc: Document) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = _rows(doc)
    with path.open("w", newline="") as f:
        if rows:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

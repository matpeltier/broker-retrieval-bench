"""Load and enrich the workspace manifest."""
from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field

from broker_retrieval_bench.gold.normalization import (
    normalize_line_of_business as _gold_normalize_line_of_business,
)


def _normalize_line_of_business(product: str | None) -> str | None:
    """Normalize a product string to a line-of-business slug, tolerating unknowns."""
    if product is None:
        return None
    try:
        return _gold_normalize_line_of_business(product)
    except ValueError:
        return None


class DocumentRecord(BaseModel):
    document_id: str
    source_system: str
    path: str
    format: str
    document_type: str
    client_id: str | None = None
    account_id: str | None = None
    carrier_id: str | None = None
    policy_id: str | None = None
    version_id: str | None = None
    is_current_version: bool = True
    is_duplicate_of: str | None = None
    is_distractor: bool = False
    noise_tags: list[str] = Field(default_factory=list)
    content_summary: str = ""
    effective_date: str | None = None
    expiry_date: str | None = None
    created_at: str | None = None
    line_of_business: str | None = None


class ManifestData(BaseModel):
    documents: list[DocumentRecord]
    by_id: dict[str, DocumentRecord]
    raw: dict


def load_manifest(manifest_path: Path, workspace_root: Path) -> ManifestData:
    """Parse a workspace manifest and enrich each document with line-of-business."""
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    raw = yaml.safe_load(manifest_path.read_text())

    documents = raw.get("documents")
    if not isinstance(documents, list):
        raise ValueError("Manifest 'documents' is missing or not a list")

    policies = {p["policy_id"]: p for p in raw.get("policies", [])}

    records: list[DocumentRecord] = []
    by_id: dict[str, DocumentRecord] = {}
    for entry in documents:
        policy_id = entry.get("policy_id")
        product = policies.get(policy_id, {}).get("product") if policy_id else None
        line_of_business = _normalize_line_of_business(product)

        record = DocumentRecord(**entry, line_of_business=line_of_business)
        records.append(record)
        by_id[record.document_id] = record

    return ManifestData(documents=records, by_id=by_id, raw=raw)

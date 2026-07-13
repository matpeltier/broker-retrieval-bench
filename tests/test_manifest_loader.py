from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from broker_retrieval_bench.indexing.manifest_loader import (
    DocumentRecord,
    ManifestData,
    load_manifest,
)


def _make_manifest(tmp_path: Path):
    workspace = tmp_path / "synthetic_workspace"
    (workspace / "drive" / "clients" / "acme" / "policies").mkdir(parents=True)
    (
        workspace / "drive" / "clients" / "acme" / "policies" / "eo_policy_2026_current.pdf"
    ).write_text("policy")
    manifest = {
        "generation_config": {"random_seed": 42},
        "clients": [{"client_id": "client_acme", "legal_name": "Acme Ltd"}],
        "accounts": [{"account_id": "acct_acme_2026", "client_id": "client_acme"}],
        "carriers": [{"carrier_id": "carrier_harbor", "name": "Harbor Mutual"}],
        "policies": [
            {
                "policy_id": "pol_acme_2026",
                "client_id": "client_acme",
                "carrier_id": "carrier_harbor",
                "product": "E&O",
                "effective_date": "2026-01-01",
                "expiry_date": "2026-12-31",
            }
        ],
        "crm_records": [],
        "email_threads": [],
        "documents": [
            {
                "document_id": "doc_policy_acme_2026_current",
                "source_system": "drive",
                "path": "synthetic_workspace/drive/clients/acme/policies/eo_policy_2026_current.pdf",
                "format": "pdf",
                "document_type": "policy",
                "client_id": "client_acme",
                "account_id": "acct_acme_2026",
                "carrier_id": "carrier_harbor",
                "policy_id": "pol_acme_2026",
                "version_id": "v2026_current",
                "is_current_version": True,
                "is_duplicate_of": None,
                "is_distractor": False,
                "noise_tags": [],
                "content_summary": "Current E&O policy.",
                "effective_date": "2026-01-01",
                "expiry_date": "2026-12-31",
                "created_at": "2026-01-01T00:00:00",
            }
        ],
        "relationships": {},
    }
    manifest_path = tmp_path / "manifests" / "workspace_manifest.yaml"
    manifest_path.parent.mkdir(parents=True)
    manifest_path.write_text(yaml.safe_dump(manifest))
    return manifest_path, workspace


def test_load_manifest_enriches_line_of_business(tmp_path: Path):
    manifest_path, workspace = _make_manifest(tmp_path)
    data = load_manifest(manifest_path, workspace)
    assert isinstance(data, ManifestData)
    assert len(data.documents) == 1
    doc = data.documents[0]
    assert doc.document_id == "doc_policy_acme_2026_current"
    assert doc.line_of_business == "professional_liability"
    assert data.by_id["doc_policy_acme_2026_current"].document_id == doc.document_id


def test_load_manifest_missing_file(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_manifest(tmp_path / "missing.yaml", tmp_path)


def test_load_manifest_line_normalization():
    from broker_retrieval_bench.indexing.manifest_loader import _normalize_line_of_business

    assert _normalize_line_of_business("E&O") == "professional_liability"
    assert _normalize_line_of_business("Professional Liability") == "professional_liability"
    assert _normalize_line_of_business("General Liability") == "general_liability"
    assert _normalize_line_of_business("Cyber Liability") == "cyber_liability"
    assert _normalize_line_of_business("Property") == "property"
    assert _normalize_line_of_business("Management Liability") == "management_liability"
    assert _normalize_line_of_business(None) is None

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from broker_retrieval_bench.gold.models import RetrievalTask
from broker_retrieval_bench.indexing.manifest_loader import load_manifest
from broker_retrieval_bench.indexing.sqlite_index import build_index
from broker_retrieval_bench.retrieval.bm25 import BM25Retriever
from broker_retrieval_bench.retrieval.filters import build_filters
from broker_retrieval_bench.retrieval.models import MetadataFilters


def _index(tmp_path: Path):
    workspace = tmp_path / "synthetic_workspace"
    (workspace / "drive" / "clients" / "acme").mkdir(parents=True)
    (workspace / "drive" / "clients" / "acme" / "eo_policy_2026_current.md").write_text(
        "Acme Ltd Professional Liability policy 2026 current."
    )
    (workspace / "drive" / "clients" / "acme" / "eo_policy_2025_stale.md").write_text(
        "Acme Ltd E&O policy 2025 stale version."
    )
    (workspace / "drive" / "clients" / "beta" / "policies").mkdir(parents=True)
    (workspace / "drive" / "clients" / "beta" / "policies" / "eo_policy_2026.md").write_text(
        "Beta Ltd E&O policy 2026."
    )
    manifest = {
        "generation_config": {},
        "clients": [],
        "accounts": [],
        "carriers": [],
        "policies": [
            {"policy_id": "pol_acme_2026", "client_id": "client_acme", "carrier_id": "c1", "product": "E&O"},
            {"policy_id": "pol_acme_2025", "client_id": "client_acme", "carrier_id": "c1", "product": "E&O"},
            {"policy_id": "pol_beta_2026", "client_id": "client_beta", "carrier_id": "c1", "product": "E&O"},
        ],
        "crm_records": [],
        "email_threads": [],
        "documents": [
            {
                "document_id": "doc_acme_current",
                "source_system": "drive",
                "path": "drive/clients/acme/eo_policy_2026_current.md",
                "format": "md",
                "document_type": "policy",
                "client_id": "client_acme",
                "account_id": "acct_acme_2026",
                "policy_id": "pol_acme_2026",
                "is_current_version": True,
                "is_distractor": False,
                "noise_tags": [],
            },
            {
                "document_id": "doc_acme_stale",
                "source_system": "drive",
                "path": "drive/clients/acme/eo_policy_2025_stale.md",
                "format": "md",
                "document_type": "policy",
                "client_id": "client_acme",
                "account_id": "acct_acme_2026",
                "policy_id": "pol_acme_2025",
                "is_current_version": False,
                "is_distractor": False,
                "noise_tags": ["stale_version"],
            },
            {
                "document_id": "doc_beta_current",
                "source_system": "drive",
                "path": "drive/clients/beta/policies/eo_policy_2026.md",
                "format": "md",
                "document_type": "policy",
                "client_id": "client_beta",
                "account_id": "acct_beta_2026",
                "policy_id": "pol_beta_2026",
                "is_current_version": True,
                "is_distractor": False,
                "noise_tags": [],
            },
        ],
        "relationships": {},
    }
    manifest_path = tmp_path / "manifests" / "workspace_manifest.yaml"
    manifest_path.parent.mkdir(parents=True)
    manifest_path.write_text(yaml.safe_dump(manifest))
    manifest_data = load_manifest(manifest_path, workspace)
    dest = tmp_path / "index.db"
    build_index(manifest_data, dest, workspace)
    return dest, manifest_data


def test_build_filters_from_task():
    task = RetrievalTask(
        task_id="t1",
        task_family="submission_context_assembly",
        line_of_business="professional_liability",
        client_id="client_acme",
        account_id="acct_acme_2026",
        target_year=2026,
        user_query="Find Acme E&O policy.",
        required_documents=["doc_acme_current"],
        supporting_documents=[],
        distractor_documents=[],
        forbidden_documents=[],
    )
    filters = build_filters(task)
    assert filters == MetadataFilters(
        client_id="client_acme", account_id="acct_acme_2026", line_of_business="professional_liability"
    )


def test_bm25_retriever_filters_by_client(tmp_path: Path):
    dest, manifest = _index(tmp_path)
    retriever = BM25Retriever(dest, manifest)
    results = retriever.retrieve(
        "Acme policy",
        MetadataFilters(client_id="client_acme", account_id="acct_acme_2026", line_of_business="professional_liability"),
        top_k=10,
    )
    ids = [r.document_id for r in results]
    assert "doc_acme_current" in ids
    assert "doc_beta_current" not in ids


def test_bm25_retriever_returns_rank_and_score(tmp_path: Path):
    dest, manifest = _index(tmp_path)
    retriever = BM25Retriever(dest, manifest)
    results = retriever.retrieve(
        "policy",
        MetadataFilters(client_id="client_acme"),
        top_k=10,
    )
    assert len(results) == 2
    assert results[0].rank == 1
    assert results[1].rank == 2
    assert isinstance(results[0].score, float)


def test_bm25_retriever_long_natural_language_query_returns_results(tmp_path: Path):
    """Regression: long natural-language queries must not silently return empty.

    The gold retrieval tasks use queries like
    'Find the current E&O policy and current loss history for Atlas Consulting.
     Ignore old drafts, archived policies, and stale loss runs.'
    With an implicit-AND join across 17+ tokens, FTS5 matches no document
    and BM25 returns []. Joining tokens with OR fixes this.
    """
    dest, manifest = _index(tmp_path)
    retriever = BM25Retriever(dest, manifest)
    # Minimal metadata filter that includes the acme documents.
    filters = MetadataFilters(client_id="client_acme")
    query = (
        "Find the current E&O policy and current loss history for Atlas Consulting. "
        "Ignore old drafts, archived policies, and stale loss runs."
    )
    results = retriever.retrieve(query, filters, top_k=10)
    assert len(results) > 0, "long natural-language query should return at least one matching document"
    # The current Acme policy should be among the top results.
    ids = [r.document_id for r in results]
    assert "doc_acme_current" in ids

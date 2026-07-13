from __future__ import annotations

from broker_retrieval_bench.models import Document, DocumentType, Workspace

from ._workspace_factory import build_tiny_workspace


def test_tiny_workspace_has_expected_docs():
    w = build_tiny_workspace()
    assert isinstance(w, Workspace)
    ids = {d.document_id for d in w.documents}
    assert "doc_policy_novasys_2026_current" in ids
    assert "doc_policy_novasys_2025_stale" in ids
    assert "doc_loss_run_novasys_2026_current" in ids
    assert "doc_questionnaire_novasys_2026_current" in ids
    assert "doc_crm_record_novasys_2026" in ids
    assert "doc_email_thread_novasys_recent" in ids
    assert "doc_registry_extract_novasys_current" in ids
    assert "doc_carrier_requirements_generic_eo" in ids
    assert "doc_policy_novasys_cyber_2026" in ids
    assert "doc_policy_novasys_parent_company_2026" in ids


def test_tiny_workspace_has_clients_and_accounts():
    w = build_tiny_workspace()
    clients = {c.client_id for c in w.clients}
    accounts = {a.account_id for a in w.accounts}
    assert "client_novasys" in clients and "client_acme" in clients
    assert "acct_novasys_2026" in accounts


def test_stale_policy_marked():
    w = build_tiny_workspace()
    stale = next(d for d in w.documents if d.document_id == "doc_policy_novasys_2025_stale")
    assert stale.is_current_version is False
    assert "stale_version" in stale.noise_tags

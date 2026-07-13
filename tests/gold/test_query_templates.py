from __future__ import annotations

from broker_retrieval_bench.gold.query_templates import (
    LOB_LABELS,
    render_current_version_query,
    render_entity_disambiguation_query,
    render_missing_document_query,
    render_submission_context_query,
)


def test_submission_query():
    q = render_submission_context_query(client_name="NovaSys Consulting", year=2026, lob_label="E&O")
    assert "2026" in q and "NovaSys Consulting" in q and "E&O" in q
    assert "current policy" in q.lower()


def test_missing_document_query():
    q = render_missing_document_query(client_name="Acme Corp", year=2025, lob_label="General Liability")
    assert "2025" in q and "Acme Corp" in q and "General Liability" in q
    assert "identify whether" in q.lower()


def test_current_version_query():
    q = render_current_version_query(client_name="Acme Corp", year=2026, lob_label="E&O")
    assert "Acme Corp" in q and "ignore old" in q.lower()


def test_entity_disambiguation_query():
    q = render_entity_disambiguation_query(
        client_name="NovaSys", year=2026, lob_label="E&O", legal_name="NovaSys Consulting Ltd"
    )
    assert "NovaSys Consulting Ltd" in q
    assert "parent company" in q.lower() or "subsidiary" in q.lower()


def test_lob_labels_cover_all_slugs():
    assert set(LOB_LABELS.values())  # non-empty
    assert LOB_LABELS["professional_liability"] == "E&O"

from __future__ import annotations

import random

from broker_retrieval_bench.gold.query_templates import (
    LOB_LABELS,
    render_current_version_query,
    render_entity_disambiguation_query,
    render_missing_document_query,
    render_submission_context_query,
)


def test_submission_query():
    q = render_submission_context_query(client_name="NovaSys Consulting", year=2026, lob_label="E&O")
    assert "2026" in q and "NovaSys Consulting" in q
    assert any(term in q for term in ("E&O", "professional liability", "professional indemnity"))


def test_missing_document_query():
    q = render_missing_document_query(client_name="Acme Corp", year=2025, lob_label="General Liability")
    assert "2025" in q and "Acme Corp" in q and "General Liability" in q
    assert any(term in q for term in ("loss run", "loss history", "claims history"))


def test_current_version_query():
    q = render_current_version_query(client_name="Acme Corp", year=2026, lob_label="E&O")
    assert "Acme Corp" in q and "ignore old" in q.lower()
    assert any(term in q for term in ("E&O", "professional liability", "professional indemnity"))
    assert any(term in q for term in ("loss run", "loss history", "claims history"))


def test_entity_disambiguation_query():
    q = render_entity_disambiguation_query(
        client_name="NovaSys", year=2026, lob_label="E&O", legal_name="NovaSys Consulting Ltd"
    )
    assert "NovaSys Consulting Ltd" in q
    assert "parent company" in q.lower() or "subsidiary" in q.lower()
    assert any(term in q for term in ("E&O", "professional liability", "professional indemnity"))


def test_lob_labels_cover_all_slugs():
    assert set(LOB_LABELS.values())  # non-empty
    assert LOB_LABELS["professional_liability"] == "E&O"


def test_render_current_version_query_is_deterministic_with_seed():
    rng = random.Random(42)
    a = render_current_version_query(
        client_name="Acme Corp", year=2026, lob_label="E&O", lob="professional_liability", rng=rng
    )
    rng = random.Random(42)
    b = render_current_version_query(
        client_name="Acme Corp", year=2026, lob_label="E&O", lob="professional_liability", rng=rng
    )
    assert a == b


def test_render_current_version_query_varies_across_seeds():
    a = render_current_version_query(
        client_name="Acme Corp", year=2026, lob_label="E&O", lob="professional_liability", rng=random.Random(1)
    )
    b = render_current_version_query(
        client_name="Acme Corp", year=2026, lob_label="E&O", lob="professional_liability", rng=random.Random(2)
    )
    assert a != b

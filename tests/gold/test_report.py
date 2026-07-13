from __future__ import annotations

from broker_retrieval_bench.gold.models import GoldDataset, RetrievalTask
from broker_retrieval_bench.gold.report import render_task_generation_report


def _ds():
    tasks = [
        RetrievalTask(
            task_id="task_submission_client_novasys_2026",
            task_family="submission_context_assembly",
            line_of_business="professional_liability",
            client_id="client_novasys",
            account_id="acct_novasys_2026",
            target_year=2026,
            user_query="q",
            required_documents=["doc_policy_novasys_2026_current"],
            supporting_documents=[],
            distractor_documents=["doc_policy_novasys_2025_stale"],
            forbidden_documents=["doc_policy_novasys_cyber_2026"],
            evaluation_notes="",
        ),
        RetrievalTask(
            task_id="task_missing_doc_client_acme_2026",
            task_family="missing_document_check",
            line_of_business="general_liability",
            client_id="client_acme",
            account_id="acct_acme_2026",
            target_year=2026,
            user_query="q",
            required_documents=["doc_policy_acme_2026_current"],
            supporting_documents=[],
            distractor_documents=[],
            forbidden_documents=["doc_policy_novasys_parent_company_2026"],
            evaluation_notes="",
        ),
    ]
    return GoldDataset(tasks=tasks, requested_count=50, produced_count=2, generation_seed=42)


def test_report_contains_counts():
    md = render_task_generation_report(_ds())
    assert "Requested tasks" in md and "50" in md
    assert "Produced tasks" in md and "2" in md
    assert "Generation seed" in md and "42" in md


def test_report_contains_family_table():
    md = render_task_generation_report(_ds())
    assert "submission_context_assembly" in md
    assert "missing_document_check" in md


def test_report_contains_eo_vs_non_eo():
    md = render_task_generation_report(_ds())
    assert "E&O / Professional Liability" in md
    assert "non-E&O" in md


def test_report_counts_stale_and_wrong_entity_distractors():
    md = render_task_generation_report(_ds())
    # one task has a stale-version distractor, two tasks have wrong-entity forbidden docs
    assert "stale-version distractors" in md.lower() or "stale version" in md.lower()
    assert "wrong-entity" in md.lower()

from __future__ import annotations

from broker_retrieval_bench.gold.candidate_selector import TaskCandidate
from broker_retrieval_bench.gold.family_builder import TaskFamilyBuilder


def _cand(**o):
    base = dict(
        client_id="client_novasys",
        client_name="NovaSys",
        legal_name="NovaSys Consulting Ltd",
        account_id="acct_novasys_2026",
        line_of_business="professional_liability",
        target_year=2026,
        is_eo=True,
        has_noise=True,
    )
    base.update(o)
    return TaskCandidate(**base)


def test_build_submission_task():
    t = TaskFamilyBuilder().build(_cand(), "submission_context_assembly")
    assert t.task_family == "submission_context_assembly"
    assert t.task_id == "task_submission_novasys_2026_professional_liability"
    assert t.line_of_business == "professional_liability"
    assert "NovaSys" in t.user_query
    assert t.required_documents == ["__placeholder__"]


def test_build_entity_task_includes_legal_name():
    t = TaskFamilyBuilder().build(_cand(), "entity_disambiguation")
    assert "NovaSys Consulting Ltd" in t.user_query


def test_build_all_returns_four_families():
    tasks = TaskFamilyBuilder().build_all(_cand())
    families = {t.task_family for t in tasks}
    assert families == {
        "submission_context_assembly",
        "missing_document_check",
        "current_version_retrieval",
        "entity_disambiguation",
    }


def test_task_ids_unique_per_candidate():
    tasks = TaskFamilyBuilder().build_all(_cand())
    ids = [t.task_id for t in tasks]
    assert len(ids) == len(set(ids))

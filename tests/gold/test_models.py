from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from broker_retrieval_bench.gold.models import GoldDataset, RetrievalTask, load_tasks


def _task(**overrides):
    base = dict(
        task_id="task_eo_submission_novasys_2026",
        task_family="submission_context_assembly",
        line_of_business="professional_liability",
        client_id="client_novasys",
        account_id="acct_novasys_2026",
        target_year=2026,
        user_query="Prepare the 2026 E&O renewal context for NovaSys.",
        required_documents=["doc_policy_novasys_2026_current"],
        supporting_documents=["doc_email_thread_novasys_recent"],
        distractor_documents=["doc_policy_novasys_2025_stale"],
        forbidden_documents=["doc_policy_novasys_cyber_2026"],
        evaluation_notes="tests E&O context assembly",
    )
    base.update(overrides)
    return RetrievalTask(**base)


def test_retrieval_task_required_fields():
    t = _task()
    assert t.task_family == "submission_context_assembly"
    assert t.required_documents == ["doc_policy_novasys_2026_current"]


def test_retrieval_task_rejects_invalid_family():
    with pytest.raises(ValidationError):
        _task(task_family="not_a_family")


def test_retrieval_task_rejects_empty_required():
    with pytest.raises(ValidationError):
        _task(required_documents=[])


def test_gold_dataset_counts():
    ds = GoldDataset(tasks=[_task()], requested_count=50, produced_count=1, generation_seed=42)
    assert ds.produced_count == 1
    assert ds.generation_seed == 42


def test_load_tasks_roundtrip(tmp_path: Path):
    t = _task()
    path = tmp_path / "retrieval_tasks.yaml"
    path.write_text(
        "- task_id: " + t.task_id + "\n"
        "  task_family: submission_context_assembly\n"
        "  line_of_business: professional_liability\n"
        "  client_id: client_novasys\n"
        "  account_id: acct_novasys_2026\n"
        "  target_year: 2026\n"
        "  user_query: Prepare the 2026 E&O renewal context for NovaSys.\n"
        "  required_documents: [doc_policy_novasys_2026_current]\n"
        "  supporting_documents: [doc_email_thread_novasys_recent]\n"
        "  distractor_documents: [doc_policy_novasys_2025_stale]\n"
        "  forbidden_documents: [doc_policy_novasys_cyber_2026]\n"
        "  evaluation_notes: tests E&O context assembly\n",
        encoding="utf-8",
    )
    loaded = load_tasks(path)
    assert len(loaded) == 1
    assert loaded[0].task_id == t.task_id
    assert loaded[0].required_documents == ["doc_policy_novasys_2026_current"]

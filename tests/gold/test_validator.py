from __future__ import annotations

import pytest

from broker_retrieval_bench.gold.models import RetrievalTask
from broker_retrieval_bench.gold.validator import GoldValidationError, TaskValidator
from ._workspace_factory import build_tiny_workspace


def _task(**o):
    base = dict(
        task_id="task_submission_client_novasys_2026",
        task_family="submission_context_assembly",
        line_of_business="professional_liability",
        client_id="client_novasys",
        account_id="acct_novasys_2026",
        target_year=2026,
        user_query="q",
        required_documents=["doc_policy_novasys_2026_current"],
        supporting_documents=["doc_email_thread_novasys_recent"],
        distractor_documents=["doc_policy_novasys_2025_stale"],
        forbidden_documents=["doc_policy_novasys_cyber_2026"],
        evaluation_notes="",
    )
    base.update(o)
    return RetrievalTask(**base)


def test_valid_tasks_pass():
    w = build_tiny_workspace()
    out = TaskValidator().validate([_task()], w)
    assert out == [_task()]


def test_missing_document_rejected():
    w = build_tiny_workspace()
    with pytest.raises(GoldValidationError):
        TaskValidator().validate([_task(required_documents=["doc_does_not_exist"])], w)


def test_placeholder_rejected():
    w = build_tiny_workspace()
    with pytest.raises(GoldValidationError):
        TaskValidator().validate([_task(required_documents=["__placeholder__"])], w)


def test_forbidden_overlap_rejected():
    w = build_tiny_workspace()
    t = _task(forbidden_documents=["doc_policy_novasys_2026_current"])  # also required
    with pytest.raises(GoldValidationError):
        TaskValidator().validate([t], w)


def test_duplicate_task_ids_rejected():
    w = build_tiny_workspace()
    with pytest.raises(GoldValidationError):
        TaskValidator().validate([_task(), _task()], w)


def test_lob_inconsistent_with_account_rejected():
    w = build_tiny_workspace()
    t = _task(line_of_business="property")  # novasys account is E&O
    with pytest.raises(GoldValidationError):
        TaskValidator().validate([t], w)

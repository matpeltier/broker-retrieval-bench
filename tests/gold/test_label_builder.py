from __future__ import annotations

from broker_retrieval_bench.gold.candidate_selector import TaskCandidate
from broker_retrieval_bench.gold.family_builder import TaskFamilyBuilder
from broker_retrieval_bench.gold.label_builder import GoldLabelBuilder
from broker_retrieval_bench.gold.normalization import EO_SLUG

from ._workspace_factory import build_tiny_workspace


def _task_for(family: str, client_id: str = "client_novasys"):
    w = build_tiny_workspace()
    account = next(a for a in w.accounts if a.client_id == client_id)
    c = TaskCandidate(
        client_id=client_id,
        client_name="NovaSys" if client_id == "client_novasys" else "Acme",
        legal_name="NovaSys Consulting Ltd" if client_id == "client_novasys" else "Acme Corp",
        account_id=account.account_id,
        line_of_business=EO_SLUG,
        target_year=2026,
        is_eo=True,
        has_noise=True,
    )
    return w, TaskFamilyBuilder().build(c, family)


def _submission_task():
    return _task_for("submission_context_assembly")


def _current_version_task():
    return _task_for("current_version_retrieval")


def test_required_includes_current_policy_loss_run_questionnaire_crm():
    w, task = _submission_task()
    labeled = GoldLabelBuilder().assign(task, w)
    req = set(labeled.required_documents)
    assert "doc_policy_novasys_2026_current" in req
    assert "doc_loss_run_novasys_2026_current" in req
    assert "doc_questionnaire_novasys_2026_current" in req
    assert "doc_crm_record_novasys_2026" in req


def test_current_version_requires_only_policy_and_loss_run():
    w, task = _current_version_task()
    labeled = GoldLabelBuilder().assign(task, w)
    req = set(labeled.required_documents)
    assert req == {
        "doc_policy_novasys_2026_current",
        "doc_loss_run_novasys_2026_current",
    }
    sup = set(labeled.supporting_documents)
    assert "doc_questionnaire_novasys_2026_current" in sup
    assert "doc_crm_record_novasys_2026" in sup


def test_supporting_includes_email_and_registry():
    w, task = _submission_task()
    labeled = GoldLabelBuilder().assign(task, w)
    sup = set(labeled.supporting_documents)
    assert "doc_email_thread_novasys_recent" in sup
    assert "doc_registry_extract_novasys_current" in sup


def test_distractor_includes_duplicate_and_generic_requirements():
    w, task = _submission_task()
    labeled = GoldLabelBuilder().assign(task, w)
    dis = set(labeled.distractor_documents)
    assert "doc_policy_novasys_2025_duplicate" in dis
    assert "doc_carrier_requirements_generic_eo" in dis


def test_forbidden_includes_stale_cyber_and_parent_company():
    w, task = _submission_task()
    labeled = GoldLabelBuilder().assign(task, w)
    forb = set(labeled.forbidden_documents)
    assert "doc_policy_novasys_2025_stale" in forb
    assert "doc_policy_novasys_cyber_2026" in forb
    assert "doc_policy_novasys_parent_company_2026" in forb


def test_categories_are_disjoint():
    w, task = _submission_task()
    labeled = GoldLabelBuilder().assign(task, w)
    all_ids = (
        labeled.required_documents
        + labeled.supporting_documents
        + labeled.distractor_documents
        + labeled.forbidden_documents
    )
    assert len(all_ids) == len(set(all_ids)), "a document appears in >1 category"
    assert "__placeholder__" not in all_ids

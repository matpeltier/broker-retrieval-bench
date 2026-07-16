"""Dataset-level validity tests for the gold task generator.

These tests guard against the calibration defects that collapsed the benchmark
(family mix cap dropping families, wrong-LOB docs marked required, and
line-of-business filters that block cross-LOB context documents).
"""
from __future__ import annotations

from broker_retrieval_bench.config import Config
from broker_retrieval_bench.generation.entities import EntityFactory
from broker_retrieval_bench.generation.noise import NoisePlanner
from broker_retrieval_bench.gold.generator import GoldTaskGenerator
from broker_retrieval_bench.gold.models import TASK_FAMILIES
from broker_retrieval_bench.gold.normalization import EO_SLUG, normalize_line_of_business
from broker_retrieval_bench.retrieval.filters import build_filters

from ._workspace_factory import build_tiny_workspace


def _build_rich_workspace(nb_customers: int = 14, seed: int = 42) -> EntityFactory:
    """Return a deterministic multi-line workspace with enough candidates for 50 tasks."""
    cfg = Config(
        openrouter_api_key="test-key",
        text_model="test/model",
        nb_customers=nb_customers,
        nb_files_per_customer=4,
        random_seed=seed,
        nb_retrieval_tasks=50,
    )
    ws = EntityFactory.create(cfg)
    return NoisePlanner.plan(ws)


def _doc_lob(workspace, doc):
    """Return the normalized LOB for a document, mirroring label_builder / manifest_loader."""
    if doc.policy_id:
        policy = next((p for p in workspace.policies if p.policy_id == doc.policy_id), None)
        if policy and policy.product:
            try:
                return normalize_line_of_business(policy.product)
            except ValueError:
                return None
    return None


def _eligible_doc_ids(workspace, task):
    """Return the set of document ids that would pass the task's metadata filters.

    Mirrors the post-fix BM25 / vector candidate filter: documents with a
    non-None line_of_business must match the task LOB, but documents whose LOB
    is None (CRM records, email threads, registry extracts) are eligible.
    """
    filters = build_filters(task)
    eligible: set[str] = set()
    for doc in workspace.documents:
        if filters.client_id and doc.client_id != filters.client_id:
            continue
        if filters.account_id and doc.account_id != filters.account_id:
            continue
        doc_lob = _doc_lob(workspace, doc)
        if doc_lob is not None and doc_lob != filters.line_of_business:
            continue
        eligible.add(doc.document_id)
    return eligible


def test_all_four_task_families_present():
    ws = _build_rich_workspace()
    dataset = GoldTaskGenerator().generate(ws, requested_count=50, seed=42)
    families = {t.task_family for t in dataset.tasks}
    assert families == set(TASK_FAMILIES), f"missing families: {set(TASK_FAMILIES) - families}"


def test_eo_to_non_eo_ratio_is_80_20():
    ws = _build_rich_workspace()
    dataset = GoldTaskGenerator().generate(ws, requested_count=50, seed=42)
    eo = sum(1 for t in dataset.tasks if t.line_of_business == EO_SLUG)
    non_eo = len(dataset.tasks) - eo
    assert 38 <= eo <= 42, f"expected 38-42 E&O tasks, got {eo}"
    assert 8 <= non_eo <= 12, f"expected 8-12 non-E&O tasks, got {non_eo}"


def test_non_eo_tasks_present_with_dominant_eo_account_lob():
    """Regression: even when most accounts carry E&O as their first current LOB,
    the generator must still produce non-E&O tasks (not collapse to 100% E&O).
    """
    ws = _build_rich_workspace(nb_customers=30)
    dataset = GoldTaskGenerator().generate(ws, requested_count=50, seed=42)
    non_eo = sum(1 for t in dataset.tasks if t.line_of_business != EO_SLUG)
    assert non_eo > 0, f"expected non-E&O tasks, got {non_eo}"


def test_lob_mix_in_ranked_and_capped_tasks_with_dominant_eo():
    ws = _build_rich_workspace(nb_customers=30)
    dataset = GoldTaskGenerator().generate(ws, requested_count=50, seed=42)
    families = {t.task_family for t in dataset.tasks}
    assert families == set(TASK_FAMILIES), f"missing families: {set(TASK_FAMILIES) - families}"

    eo = sum(1 for t in dataset.tasks if t.line_of_business == EO_SLUG)
    non_eo = len(dataset.tasks) - eo
    assert 37 <= eo <= 43, f"expected ~40 E&O tasks, got {eo}"
    assert 7 <= non_eo <= 13, f"expected ~10 non-E&O tasks, got {non_eo}"

    # When candidates are sufficient, every family should have at least one non-E&O task.
    for family in TASK_FAMILIES:
        non_eo_in_family = [t for t in dataset.tasks if t.task_family == family and t.line_of_business != EO_SLUG]
        assert non_eo_in_family, f"no non-E&O tasks in family {family}"


def test_every_required_document_exists_in_manifest():
    ws = _build_rich_workspace()
    dataset = GoldTaskGenerator().generate(ws, requested_count=50, seed=42)
    manifest_ids = {d.document_id for d in ws.documents}
    for task in dataset.tasks:
        for doc_id in task.required_documents:
            assert doc_id in manifest_ids, f"{task.task_id}: required {doc_id} not in workspace"


def test_every_required_document_eligible_under_task_filters():
    ws = _build_rich_workspace()
    dataset = GoldTaskGenerator().generate(ws, requested_count=50, seed=42)
    for task in dataset.tasks:
        eligible = _eligible_doc_ids(ws, task)
        for doc_id in task.required_documents:
            assert doc_id in eligible, (
                f"{task.task_id}: required {doc_id} not eligible under task filters "
                f"(lob={task.line_of_business})"
            )


def test_every_task_has_at_least_one_required_document():
    ws = _build_rich_workspace()
    dataset = GoldTaskGenerator().generate(ws, requested_count=50, seed=42)
    for task in dataset.tasks:
        assert len(task.required_documents) >= 1, f"{task.task_id}: no required documents"


def test_required_cardinality_does_not_exceed_top_k_or_eligible_set():
    ws = _build_rich_workspace()
    dataset = GoldTaskGenerator().generate(ws, requested_count=50, seed=42)
    for task in dataset.tasks:
        eligible = _eligible_doc_ids(ws, task)
        n_required = len(task.required_documents)
        assert n_required <= 10, f"{task.task_id}: {n_required} required > top_k=10"
        assert n_required <= len(eligible), (
            f"{task.task_id}: {n_required} required > {len(eligible)} eligible documents"
        )


def test_generation_is_deterministic_under_same_seed():
    ws = _build_rich_workspace()
    gen = GoldTaskGenerator()
    a = gen.generate(ws, requested_count=50, seed=42)
    b = gen.generate(ws, requested_count=50, seed=42)
    assert [t.task_id for t in a.tasks] == [t.task_id for t in b.tasks]
    for ta, tb in zip(a.tasks, b.tasks):
        assert ta.user_query == tb.user_query
        assert ta.required_documents == tb.required_documents
        assert ta.supporting_documents == tb.supporting_documents
        assert ta.distractor_documents == tb.distractor_documents
        assert ta.forbidden_documents == tb.forbidden_documents


def test_stale_same_lob_eando_policy_is_forbidden_for_current_version_task():
    ws = _build_rich_workspace()
    dataset = GoldTaskGenerator().generate(ws, requested_count=50, seed=42)
    cv_tasks = [t for t in dataset.tasks if t.task_family == "current_version_retrieval" and t.line_of_business == EO_SLUG]
    assert cv_tasks, "no current_version_retrieval E&O tasks found"

    stale_doc_ids = {
        d.document_id
        for d in ws.documents
        if d.document_type == "policy"
        and not d.is_current_version
        and _doc_lob(ws, d) == EO_SLUG
    }
    assert stale_doc_ids, "no stale E&O policies in workspace"

    found = False
    for task in cv_tasks:
        if stale_doc_ids & set(task.forbidden_documents):
            found = True
            break
    assert found, (
        "no current_version_retrieval E&O task marks a stale same-LOB E&O policy as forbidden"
    )

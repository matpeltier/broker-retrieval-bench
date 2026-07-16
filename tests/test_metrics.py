from __future__ import annotations

import math

import pytest

from broker_retrieval_bench.gold.models import RetrievalTask
from broker_retrieval_bench.retrieval.metrics import (
    MetricDataInconsistencyError,
    _is_stale_doc,
    _is_wrong_entity_doc,
    aggregate,
    compute_task_metrics,
    count_stale_in_top_n,
    has_forbidden_at_10,
    has_wrong_version_at_10,
    has_wrong_version_at_n,
    mrr_at_10,
    ndcg_at_10,
    noise_at_10,
    recall_at_k,
)
from broker_retrieval_bench.retrieval.models import RetrievedDocument, RunMetrics, TaskMetrics, TaskResult


def _task():
    return RetrievalTask(
        task_id="t1",
        task_family="submission_context_assembly",
        line_of_business="professional_liability",
        client_id="client_acme",
        account_id="acct_acme_2026",
        target_year=2026,
        user_query="Find Acme E&O docs.",
        required_documents=["req1", "req2"],
        supporting_documents=["sup1"],
        distractor_documents=["dist1"],
        forbidden_documents=["forb1"],
        evaluation_notes="",
    )


def _make_task(required=None, forbidden=None, noise=None):
    """Build a minimal RetrievalTask for metric unit tests.

    ``noise`` is accepted for parity with test-call signatures but is not stored
    on the task; set per-document noise_tags via ``_make_doc`` instead.
    """
    return RetrievalTask(
        task_id="t1",
        task_family="submission_context_assembly",
        line_of_business="professional_liability",
        client_id="client_acme",
        account_id="acct_acme_2026",
        target_year=2026,
        user_query="Find Acme E&O docs.",
        required_documents=required or ["doc_required"],
        supporting_documents=[],
        distractor_documents=[],
        forbidden_documents=forbidden or [],
        evaluation_notes="",
    )


def _make_doc(
    document_id: str,
    rank: int = 1,
    document_type: str = "policy",
    is_current_version: bool = True,
    noise_tags: list[str] | None = None,
) -> RetrievedDocument:
    return RetrievedDocument(
        document_id=document_id,
        rank=rank,
        score=1.0,
        path="x",
        source_system="drive",
        document_type=document_type,
        line_of_business="professional_liability",
        is_current_version=is_current_version,
        noise_tags=noise_tags or [],
    )


def test_recall_at_k():
    assert recall_at_k(["req1", "req2"], ["req1", "other"], 2) == 0.5
    assert recall_at_k(["req1", "req2"], ["req1", "req2"], 10) == 1.0
    assert recall_at_k(["req1"], ["other"], 5) == 0.0
    # Edge cases from the brief/main spec.
    assert recall_at_k([], ["req1"], 5) == 0.0
    assert recall_at_k(["req1", "req2"], ["req2", "req1"], 2) == 1.0


def test_mrr_at_10():
    assert mrr_at_10(["req1"], ["other", "req1"]) == 0.5
    assert mrr_at_10(["req1"], ["req1"] + ["x"] * 9) == 1.0
    assert mrr_at_10(["req1"], ["x"] * 10) == 0.0
    assert mrr_at_10(["req1", "req2"], ["x", "req2", "req1"]) == 0.5


def test_ndcg_at_10():
    # Perfect ordering: required (3), supporting (1), then zeros.
    label_by_docid = {"req1": "required", "sup1": "supporting", "dist1": "distractor"}
    dcg = 3 / math.log2(2) + 1 / math.log2(3) + 0 / math.log2(4)
    ideal = 3 / math.log2(2) + 1 / math.log2(3) + 0 / math.log2(4)
    assert ndcg_at_10(label_by_docid) == pytest.approx(dcg / ideal)

    # Sub-optimal ordering: supporting first, then required, then zeros.
    label_by_docid_sub = {"sup1": "supporting", "req1": "required", "dist1": "distractor"}
    dcg_sub = 1 / math.log2(2) + 3 / math.log2(3) + 0 / math.log2(4)
    assert ndcg_at_10(label_by_docid_sub) == pytest.approx(dcg_sub / ideal)

    # All-zero gains -> nDCG is 0.
    assert ndcg_at_10({"dist1": "distractor", "forb1": "forbidden"}) == 0.0


def test_has_forbidden_at_10():
    assert has_forbidden_at_10(["forb1"], ["forb1", "x"]) is True
    assert has_forbidden_at_10(["forb1"], ["x", "y"]) is False
    assert has_forbidden_at_10(["forb1"], ["x"] * 10 + ["forb1"]) is False


def test_has_wrong_version_at_10():
    task = _task()
    top10 = [
        RetrievedDocument(
            document_id="req1",
            rank=1,
            score=1.0,
            path="x",
            source_system="drive",
            document_type="policy",
            is_current_version=False,
            noise_tags=["stale_version"],
        )
    ]
    assert has_wrong_version_at_10(top10, task) is True

    top10_ok = [
        RetrievedDocument(
            document_id="forb1",
            rank=1,
            score=1.0,
            path="x",
            source_system="drive",
            document_type="policy",
            is_current_version=False,
            noise_tags=["stale_version"],
        )
    ]
    assert has_wrong_version_at_10(top10_ok, task) is True

    top10_clean = [
        RetrievedDocument(
            document_id="req1",
            rank=1,
            score=1.0,
            path="x",
            source_system="drive",
            document_type="policy",
            is_current_version=True,
        )
    ]
    assert has_wrong_version_at_10(top10_clean, task) is False


def test_stale_eo_policy_in_forbidden_triggers_wrong_version():
    """Regression: a stale E&O policy ranked first must fire wrong_version_at_10."""
    task = _task()
    task.forbidden_documents = ["stale_eo_policy"]
    stale = RetrievedDocument(
        document_id="stale_eo_policy",
        rank=1,
        score=1.0,
        path="x",
        source_system="drive",
        document_type="policy",
        line_of_business="professional_liability",
        is_current_version=False,
        noise_tags=["stale_version"],
    )
    assert has_wrong_version_at_10([stale], task) is True


def test_stale_same_lob_branch_fires_without_forbidden():
    """Belt-and-suspenders branch catches stale same-LOB docs even with empty forbidden."""
    task = _task()
    task.forbidden_documents = []
    stale = RetrievedDocument(
        document_id="stale_eo_policy",
        rank=1,
        score=1.0,
        path="x",
        source_system="drive",
        document_type="policy",
        line_of_business="professional_liability",
        is_current_version=False,
        noise_tags=["stale_version"],
    )
    assert has_wrong_version_at_10([stale], task) is True


def test_noise_at_10():
    task = _task()
    top10 = [
        RetrievedDocument(document_id="dist1", rank=1, score=1.0, path="x", source_system="drive", document_type="note"),
        RetrievedDocument(document_id="forb1", rank=2, score=0.9, path="y", source_system="drive", document_type="note"),
        RetrievedDocument(document_id="req1", rank=3, score=0.8, path="z", source_system="drive", document_type="policy"),
    ] + [
        RetrievedDocument(document_id=f"x{i}", rank=i + 4, score=0.1, path="z", source_system="drive", document_type="note")
        for i in range(7)
    ]
    assert noise_at_10(top10, task) == 0.2

    # Empty input returns 0.
    assert noise_at_10([], task) == 0.0


def test_is_stale_doc_predicate_branches():
    task = _task()

    # a) stale required/supported policy
    stale_required = RetrievedDocument(
        document_id="req1",
        rank=1,
        score=1.0,
        path="x",
        source_system="drive",
        document_type="policy",
        line_of_business="professional_liability",
        is_current_version=False,
        noise_tags=["stale_version"],
    )
    assert _is_stale_doc(stale_required, task) is True

    # b) stale doc explicitly in forbidden_documents
    stale_forbidden = RetrievedDocument(
        document_id="forb1",
        rank=1,
        score=1.0,
        path="x",
        source_system="drive",
        document_type="policy",
        line_of_business="professional_liability",
        is_current_version=False,
        noise_tags=["stale_version"],
    )
    assert _is_stale_doc(stale_forbidden, task) is True

    # c) same LOB stale policy not present in any label set
    stale_same_lob = RetrievedDocument(
        document_id="unlabeled_stale_policy",
        rank=1,
        score=1.0,
        path="x",
        source_system="drive",
        document_type="policy",
        line_of_business="professional_liability",
        is_current_version=False,
        noise_tags=["stale_version"],
    )
    assert _is_stale_doc(stale_same_lob, task) is True

    # d) current doc is not stale
    current_doc = RetrievedDocument(
        document_id="req1",
        rank=1,
        score=1.0,
        path="x",
        source_system="drive",
        document_type="policy",
        line_of_business="professional_liability",
        is_current_version=True,
        noise_tags=[],
    )
    assert _is_stale_doc(current_doc, task) is False


def _stale_fixture():
    task = _task()
    docs = [
        RetrievedDocument(
            document_id="stale_1",
            rank=1,
            score=1.0,
            path="x",
            source_system="drive",
            document_type="policy",
            line_of_business="professional_liability",
            is_current_version=False,
            noise_tags=["stale_version"],
        ),
        RetrievedDocument(
            document_id="clean_2",
            rank=2,
            score=0.9,
            path="x",
            source_system="drive",
            document_type="policy",
            line_of_business="professional_liability",
            is_current_version=True,
            noise_tags=[],
        ),
        RetrievedDocument(
            document_id="clean_3",
            rank=3,
            score=0.8,
            path="x",
            source_system="drive",
            document_type="policy",
            line_of_business="professional_liability",
            is_current_version=True,
            noise_tags=[],
        ),
        RetrievedDocument(
            document_id="stale_4",
            rank=4,
            score=0.7,
            path="x",
            source_system="drive",
            document_type="policy",
            line_of_business="professional_liability",
            is_current_version=False,
            noise_tags=["stale_version"],
        ),
    ] + [
        RetrievedDocument(
            document_id=f"clean_{i}",
            rank=i,
            score=0.1,
            path="x",
            source_system="drive",
            document_type="policy",
            line_of_business="professional_liability",
            is_current_version=True,
            noise_tags=[],
        )
        for i in range(5, 11)
    ] + [
        RetrievedDocument(
            document_id="stale_11",
            rank=11,
            score=0.05,
            path="x",
            source_system="drive",
            document_type="policy",
            line_of_business="professional_liability",
            is_current_version=False,
            noise_tags=["stale_version"],
        ),
    ]
    return task, docs


def test_count_stale_in_top_n_counts_only_stale_in_window():
    task, retrieved = _stale_fixture()
    assert count_stale_in_top_n(retrieved, task, 10) == 2
    assert count_stale_in_top_n(retrieved, task, 1) == 1
    assert count_stale_in_top_n(retrieved, task, 3) == 1
    assert count_stale_in_top_n(retrieved, task, 5) == 2
    assert count_stale_in_top_n(retrieved, task, 11) == 3


def test_has_wrong_version_at_n_tiers():
    task, retrieved = _stale_fixture()
    assert has_wrong_version_at_n(retrieved, task, 1) is True
    assert has_wrong_version_at_n(retrieved, task, 3) is True
    assert has_wrong_version_at_n(retrieved, task, 5) is True
    assert has_wrong_version_at_n(retrieved, task, 10) is True

    task_clean = _task()
    clean_docs = [
        RetrievedDocument(
            document_id="clean",
            rank=1,
            score=1.0,
            path="x",
            source_system="drive",
            document_type="policy",
            line_of_business="professional_liability",
            is_current_version=True,
            noise_tags=[],
        ),
    ]
    assert has_wrong_version_at_n(clean_docs, task_clean, 1) is False
    assert has_wrong_version_at_n(clean_docs, task_clean, 10) is False


def test_compute_task_metrics():
    task = _task()
    retrieved = [
        RetrievedDocument(document_id="req1", rank=1, score=1.0, path="a", source_system="drive", document_type="policy"),
        RetrievedDocument(document_id="sup1", rank=2, score=0.9, path="b", source_system="drive", document_type="note"),
        RetrievedDocument(document_id="dist1", rank=3, score=0.8, path="c", source_system="drive", document_type="note"),
    ] + [
        RetrievedDocument(document_id=f"x{i}", rank=i + 4, score=0.1, path="z", source_system="drive", document_type="note")
        for i in range(7)
    ]
    metrics = compute_task_metrics(task, retrieved, top_k=10)
    assert metrics.recall_at_5 == 0.5
    assert metrics.recall_at_10 == 0.5
    assert metrics.mrr_at_10 == 1.0
    assert metrics.has_forbidden_at_10 is False
    assert metrics.noise_at_10 == 0.1


def test_aggregate():
    docs = [RetrievedDocument(document_id="x", rank=1, score=1.0, path="p", source_system="drive", document_type="note")]

    m1 = TaskMetrics(
        recall_at_5=0.5,
        recall_at_10=0.5,
        mrr_at_10=1.0,
        ndcg_at_10=0.75,
        has_forbidden_at_10=False,
        has_wrong_version_at_10=False,
        has_wrong_version_at_1=False,
        has_wrong_version_at_3=False,
        has_wrong_version_at_5=False,
        stale_documents_in_top_10=0,
        noise_at_10=0.1,
    )
    m2 = TaskMetrics(
        recall_at_5=1.0,
        recall_at_10=1.0,
        mrr_at_10=0.5,
        ndcg_at_10=0.25,
        has_forbidden_at_10=True,
        has_wrong_version_at_10=True,
        has_wrong_version_at_1=True,
        has_wrong_version_at_3=True,
        has_wrong_version_at_5=True,
        stale_documents_in_top_10=2,
        noise_at_10=0.3,
    )
    m3 = TaskMetrics(
        recall_at_5=0.0,
        recall_at_10=0.0,
        mrr_at_10=0.0,
        ndcg_at_10=0.0,
        has_forbidden_at_10=False,
        has_wrong_version_at_10=False,
        has_wrong_version_at_1=False,
        has_wrong_version_at_3=False,
        has_wrong_version_at_5=False,
        stale_documents_in_top_10=0,
        noise_at_10=0.0,
    )

    results = [
        TaskResult(
            task_id="t1",
            task_family="submission_context_assembly",
            line_of_business="professional_liability",
            query="q1",
            top_k=10,
            retrieved_documents=docs,
            metrics=m1,
        ),
        TaskResult(
            task_id="t2",
            task_family="missing_document_check",
            line_of_business="professional_liability",
            query="q2",
            top_k=10,
            retrieved_documents=docs,
            metrics=m2,
        ),
        TaskResult(
            task_id="t3",
            task_family="submission_context_assembly",
            line_of_business="cyber",
            query="q3",
            top_k=10,
            retrieved_documents=docs,
            metrics=m3,
        ),
    ]

    run = aggregate(results)

    assert run.num_tasks == 3
    assert run.recall_at_5 == pytest.approx((0.5 + 1.0 + 0.0) / 3)
    assert run.recall_at_10 == pytest.approx((0.5 + 1.0 + 0.0) / 3)
    assert run.mrr_at_10 == pytest.approx((1.0 + 0.5 + 0.0) / 3)
    assert run.ndcg_at_10 == pytest.approx((0.75 + 0.25 + 0.0) / 3)
    assert run.forbidden_at_10_rate == pytest.approx((0.0 + 1.0 + 0.0) / 3)
    assert run.wrong_version_at_10_rate == pytest.approx((0.0 + 1.0 + 0.0) / 3)
    assert run.noise_at_10_rate == pytest.approx((0.1 + 0.3 + 0.0) / 3)

    assert "submission_context_assembly" in run.by_family
    assert "missing_document_check" in run.by_family
    sca = run.by_family["submission_context_assembly"]
    assert sca["recall_at_5"] == pytest.approx((0.5 + 0.0) / 2)
    assert sca["forbidden_at_10_rate"] == pytest.approx(0.0)
    mdc = run.by_family["missing_document_check"]
    assert mdc["recall_at_5"] == pytest.approx(1.0)
    assert mdc["forbidden_at_10_rate"] == pytest.approx(1.0)

    assert "professional_liability" in run.by_line_of_business
    assert "cyber" in run.by_line_of_business
    pl = run.by_line_of_business["professional_liability"]
    assert pl["recall_at_5"] == pytest.approx((0.5 + 1.0) / 2)
    assert pl["noise_at_10_rate"] == pytest.approx((0.1 + 0.3) / 2)
    cy = run.by_line_of_business["cyber"]
    assert cy["recall_at_5"] == pytest.approx(0.0)
    assert cy["noise_at_10_rate"] == pytest.approx(0.0)


def test_aggregate_emits_new_wrong_version_rates():
    from broker_retrieval_bench.retrieval.metrics import _metrics_dict

    m1 = TaskMetrics(
        recall_at_5=0.5,
        recall_at_10=0.5,
        mrr_at_10=1.0,
        ndcg_at_10=0.75,
        has_forbidden_at_10=False,
        has_wrong_version_at_10=True,
        has_wrong_version_at_1=True,
        has_wrong_version_at_3=True,
        has_wrong_version_at_5=True,
        stale_documents_in_top_10=2,
        noise_at_10=0.1,
    )
    m2 = TaskMetrics(
        recall_at_5=1.0,
        recall_at_10=1.0,
        mrr_at_10=0.5,
        ndcg_at_10=0.25,
        has_forbidden_at_10=True,
        has_wrong_version_at_10=True,
        has_wrong_version_at_1=False,
        has_wrong_version_at_3=True,
        has_wrong_version_at_5=True,
        stale_documents_in_top_10=1,
        noise_at_10=0.3,
    )
    m3 = TaskMetrics(
        recall_at_5=0.0,
        recall_at_10=0.0,
        mrr_at_10=0.0,
        ndcg_at_10=0.0,
        has_forbidden_at_10=False,
        has_wrong_version_at_10=False,
        has_wrong_version_at_1=False,
        has_wrong_version_at_3=False,
        has_wrong_version_at_5=False,
        stale_documents_in_top_10=0,
        noise_at_10=0.0,
    )

    results = [
        TaskResult(
            task_id="t1",
            task_family="submission_context_assembly",
            line_of_business="professional_liability",
            query="q1",
            top_k=10,
            retrieved_documents=[],
            metrics=m1,
        ),
        TaskResult(
            task_id="t2",
            task_family="missing_document_check",
            line_of_business="professional_liability",
            query="q2",
            top_k=10,
            retrieved_documents=[],
            metrics=m2,
        ),
        TaskResult(
            task_id="t3",
            task_family="submission_context_assembly",
            line_of_business="cyber",
            query="q3",
            top_k=10,
            retrieved_documents=[],
            metrics=m3,
        ),
    ]

    run = aggregate(results)
    assert run.wrong_version_at_1_rate == pytest.approx(1.0 / 3.0)
    assert run.wrong_version_at_3_rate == pytest.approx(2.0 / 3.0)
    assert run.wrong_version_at_5_rate == pytest.approx(2.0 / 3.0)
    assert run.average_stale_documents_in_top_10 == pytest.approx((2.0 + 1.0 + 0.0) / 3.0)

    # Breakdown dicts carry the new fields too.
    sca = run.by_family["submission_context_assembly"]
    assert sca["wrong_version_at_1_rate"] == pytest.approx(0.5)
    assert sca["average_stale_documents_in_top_10"] == pytest.approx(1.0)

    # _metrics_dict surface all 16 keys.
    d = _metrics_dict([m1, m2])
    assert set(d.keys()) == {
        "recall_at_5",
        "recall_at_10",
        "mrr_at_10",
        "ndcg_at_10",
        "forbidden_at_10_rate",
        "wrong_version_at_10_rate",
        "wrong_version_at_1_rate",
        "wrong_version_at_3_rate",
        "wrong_version_at_5_rate",
        "average_stale_documents_in_top_10",
        "noise_at_10_rate",
        "wrong_entity_at_10_rate",
        "wrong_entity_at_1_rate",
        "wrong_entity_at_3_rate",
        "wrong_entity_at_5_rate",
        "average_wrong_entity_documents_in_top_10",
    }


def test_aggregate_empty():
    run = aggregate([])
    assert run.num_tasks == 0
    assert run.recall_at_5 == 0.0
    assert run.by_family == {}
    assert run.by_line_of_business == {}
    assert run.wrong_version_at_1_rate == 0.0
    assert run.average_stale_documents_in_top_10 == 0.0


def test_wrong_entity_current_doc_not_counted_as_wrong_version():
    """A current (is_current_version=True) forbidden doc tagged wrong_entity must NOT be a wrong version."""
    task = _make_task(forbidden=["doc_other_entity"], noise={"doc_other_entity": ["wrong_entity"]})
    doc = _make_doc("doc_other_entity", document_type="policy", is_current_version=True, noise_tags=["wrong_entity"])
    assert _is_stale_doc(doc, task) is False
    assert _is_wrong_entity_doc(doc, task) is True


def test_stale_version_doc_counted_as_wrong_version_not_wrong_entity():
    """A stale policy tagged stale_version must be wrong_version but NOT wrong_entity."""
    task = _make_task(forbidden=["doc_stale"], noise={"doc_stale": ["stale_version"]})
    doc = _make_doc("doc_stale", document_type="policy", is_current_version=False, noise_tags=["stale_version"])
    assert _is_stale_doc(doc, task) is True
    assert _is_wrong_entity_doc(doc, task) is False


def test_wrong_entity_at_1_separated_from_wrong_version_at_1():
    """A current wrong-entity doc at rank 1 → wrong_entity_at_1 True, wrong_version_at_1 False."""
    task = _make_task(forbidden=["doc_other_entity"], noise={"doc_other_entity": ["wrong_entity"]})
    docs = [
        _make_doc("doc_other_entity", rank=1, is_current_version=True, noise_tags=["wrong_entity"]),
        _make_doc("doc_required", rank=2, is_current_version=True, noise_tags=[]),
    ]
    m = compute_task_metrics(task, docs, top_k=10)
    assert m.has_wrong_entity_at_1 is True
    assert m.has_wrong_version_at_1 is False


def test_stale_consistency_check_raises_when_stale_tag_but_current():
    """noise_tags=['stale_version'] + is_current_version=True → MetricDataInconsistencyError."""
    task = _make_task(required=["doc_a"], noise={})
    doc = _make_doc("doc_a", is_current_version=True, noise_tags=["stale_version"])
    with pytest.raises(MetricDataInconsistencyError):
        compute_task_metrics(task, [doc], top_k=10)

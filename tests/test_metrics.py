from __future__ import annotations

import math

import pytest

from broker_retrieval_bench.gold.models import RetrievalTask
from broker_retrieval_bench.retrieval.metrics import (
    aggregate,
    compute_task_metrics,
    has_forbidden_at_10,
    has_wrong_version_at_10,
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
        noise_at_10=0.1,
    )
    m2 = TaskMetrics(
        recall_at_5=1.0,
        recall_at_10=1.0,
        mrr_at_10=0.5,
        ndcg_at_10=0.25,
        has_forbidden_at_10=True,
        has_wrong_version_at_10=True,
        noise_at_10=0.3,
    )
    m3 = TaskMetrics(
        recall_at_5=0.0,
        recall_at_10=0.0,
        mrr_at_10=0.0,
        ndcg_at_10=0.0,
        has_forbidden_at_10=False,
        has_wrong_version_at_10=False,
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


def test_aggregate_empty():
    run = aggregate([])
    assert run.num_tasks == 0
    assert run.recall_at_5 == 0.0
    assert run.by_family == {}
    assert run.by_line_of_business == {}

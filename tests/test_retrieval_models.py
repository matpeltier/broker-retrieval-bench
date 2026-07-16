from __future__ import annotations

from broker_retrieval_bench.retrieval.models import (
    MetadataFilters,
    RetrievedDocument,
    RetrievalTask,
    RunMetrics,
    TaskMetrics,
    TaskResult,
)


def test_metadata_filters_optional():
    filters = MetadataFilters()
    assert filters.client_id is None
    assert filters.account_id is None
    assert filters.line_of_business is None


def test_retrieved_document_defaults():
    d = RetrievedDocument(
        document_id="doc_1",
        rank=1,
        score=1.0,
        path="synthetic_workspace/x.md",
        source_system="drive",
        document_type="policy",
    )
    assert d.is_current_version is True
    assert d.noise_tags == []
    assert d.line_of_business is None
    assert d.label is None
    assert d.bm25_rank is None
    assert d.bm25_score is None
    assert d.vector_rank is None
    assert d.vector_score is None
    assert d.hybrid_score is None


def test_task_result_schema():
    result = TaskResult(
        task_id="task_1",
        task_family="submission_context_assembly",
        line_of_business="professional_liability",
        query="Find Acme E&O documents.",
        top_k=10,
        retrieved_documents=[],
        metrics=TaskMetrics(
            recall_at_5=0.5,
            recall_at_10=1.0,
            mrr_at_10=1.0,
            ndcg_at_10=0.9,
            has_forbidden_at_10=False,
            has_wrong_version_at_10=False,
            has_wrong_version_at_1=False,
            has_wrong_version_at_3=False,
            has_wrong_version_at_5=False,
            stale_documents_in_top_10=0,
            noise_at_10=0.0,
        ),
    )
    assert result.metrics.recall_at_10 == 1.0


def test_run_metrics_schema():
    metrics = RunMetrics(
        recall_at_5=0.5,
        recall_at_10=1.0,
        mrr_at_10=1.0,
        ndcg_at_10=0.9,
        forbidden_at_10_rate=0.0,
        wrong_version_at_10_rate=0.0,
        wrong_version_at_1_rate=0.0,
        wrong_version_at_3_rate=0.0,
        wrong_version_at_5_rate=0.0,
        average_stale_documents_in_top_10=0.0,
        noise_at_10_rate=0.0,
        num_tasks=1,
    )
    assert metrics.num_tasks == 1
    assert metrics.by_family == {}
    assert metrics.by_line_of_business == {}


def test_retrieval_task_re_exported():
    from broker_retrieval_bench.gold.models import RetrievalTask as GoldRetrievalTask

    assert RetrievalTask is GoldRetrievalTask

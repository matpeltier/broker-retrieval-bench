from __future__ import annotations

from pathlib import Path

import yaml

from broker_retrieval_bench.gold.models import RetrievalTask
from broker_retrieval_bench.retrieval.metrics import aggregate, compute_task_metrics
from broker_retrieval_bench.retrieval.models import RetrievedDocument, RunMetrics, TaskResult
from broker_retrieval_bench.retrieval.report import build_report, write_report


def test_build_report_contains_required_sections():
    task = RetrievalTask(
        task_id="t1",
        task_family="submission_context_assembly",
        line_of_business="professional_liability",
        client_id="client_acme",
        account_id="acct_acme_2026",
        target_year=2026,
        user_query="Find docs.",
        required_documents=["doc_1"],
        supporting_documents=[],
        distractor_documents=[],
        forbidden_documents=[],
    )
    retrieved = [
        RetrievedDocument(document_id="doc_1", rank=1, score=1.0, path="x", source_system="drive", document_type="policy"),
    ]
    metrics = compute_task_metrics(task, retrieved, top_k=10)
    result = TaskResult(
        task_id=task.task_id,
        task_family=task.task_family,
        line_of_business=task.line_of_business,
        query=task.user_query,
        top_k=10,
        retrieved_documents=retrieved,
        metrics=metrics,
    )
    run_metrics = aggregate([result])
    report = build_report(run_metrics, [result], {"strategy": "bm25", "top_k": 10})
    assert "# Retrieval Run Report" in report
    assert "Aggregate Metrics" in report
    assert "Metrics by Task Family" in report
    assert "Metrics by Line of Business" in report
    assert "Worst Tasks" in report
    assert "Tasks with Forbidden Documents" in report


def test_write_report_reads_run_dir_and_writes_report_md(tmp_path: Path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()

    config = {"strategy": "bm25", "top_k": 10, "timestamp": "2026-01-01T00:00:00+00:00"}
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))

    task = RetrievalTask(
        task_id="t1",
        task_family="submission_context_assembly",
        line_of_business="professional_liability",
        client_id="client_acme",
        account_id="acct_acme_2026",
        target_year=2026,
        user_query="Find docs.",
        required_documents=["doc_1"],
        supporting_documents=[],
        distractor_documents=[],
        forbidden_documents=[],
    )
    retrieved = [
        RetrievedDocument(document_id="doc_1", rank=1, score=1.0, path="x", source_system="drive", document_type="policy"),
    ]
    metrics = compute_task_metrics(task, retrieved, top_k=10)
    result = TaskResult(
        task_id=task.task_id,
        task_family=task.task_family,
        line_of_business=task.line_of_business,
        query=task.user_query,
        top_k=10,
        retrieved_documents=retrieved,
        metrics=metrics,
    )
    run_metrics = aggregate([result])

    (run_dir / "metrics.json").write_text(run_metrics.model_dump_json(indent=2))
    (run_dir / "results.jsonl").write_text(result.model_dump_json() + "\n")

    report_path = write_report(run_dir)

    assert report_path == run_dir / "report.md"
    assert report_path.exists()
    expected = build_report(run_metrics, [result], config)
    assert report_path.read_text() == expected


def _result_with_stale(task_id: str, *, at_1: bool, at_10: bool, family: str = "submission_context_assembly") -> TaskResult:
    from broker_retrieval_bench.retrieval.models import TaskMetrics

    retrieved = [
        RetrievedDocument(
            document_id="stale" if at_1 or at_10 else "clean",
            rank=1,
            score=1.0,
            path="x",
            source_system="drive",
            document_type="policy",
            line_of_business="professional_liability",
            is_current_version=not (at_1 or at_10),
            noise_tags=["stale_version"] if (at_1 or at_10) else [],
        ),
    ]
    return TaskResult(
        task_id=task_id,
        task_family=family,
        line_of_business="professional_liability",
        query="q",
        top_k=10,
        retrieved_documents=retrieved,
        metrics=TaskMetrics(
            recall_at_5=0.0,
            recall_at_10=0.0,
            mrr_at_10=0.0,
            ndcg_at_10=0.0,
            has_forbidden_at_10=False,
            has_wrong_version_at_10=at_10 or at_1,
            has_wrong_version_at_1=at_1,
            has_wrong_version_at_3=at_1,
            has_wrong_version_at_5=at_1,
            stale_documents_in_top_10=1 if (at_1 or at_10) else 0,
            noise_at_10=0.0,
        ),
    )


def test_report_aggregate_metrics_show_tiered_wrong_version_rates():
    result = _result_with_stale("t1", at_1=True, at_10=True)
    run_metrics = RunMetrics(
        recall_at_5=0.0,
        recall_at_10=0.0,
        mrr_at_10=0.0,
        ndcg_at_10=0.0,
        forbidden_at_10_rate=0.0,
        wrong_version_at_10_rate=1.0,
        wrong_version_at_1_rate=1.0,
        wrong_version_at_3_rate=1.0,
        wrong_version_at_5_rate=1.0,
        average_stale_documents_in_top_10=1.0,
        noise_at_10_rate=0.0,
        num_tasks=1,
    )
    report = build_report(run_metrics, [result], {"strategy": "bm25", "top_k": 10})
    assert "## Aggregate Metrics" in report
    assert "Wrong-version@1 rate" in report
    assert "Wrong-version@3 rate" in report
    assert "Wrong-version@5 rate" in report
    assert "Average stale documents in top-10" in report


def test_report_failure_patterns_breaks_stale_first_vs_elsewhere():
    results = [
        _result_with_stale("t_first", at_1=True, at_10=True),
        _result_with_stale("t_lower_a", at_1=False, at_10=True, family="missing_document_check"),
        _result_with_stale("t_lower_b", at_1=False, at_10=True, family="current_version_retrieval"),
    ]
    run_metrics = RunMetrics(
        recall_at_5=0.0,
        recall_at_10=0.0,
        mrr_at_10=0.0,
        ndcg_at_10=0.0,
        forbidden_at_10_rate=0.0,
        wrong_version_at_10_rate=1.0,
        wrong_version_at_1_rate=1.0 / 3.0,
        wrong_version_at_3_rate=1.0 / 3.0,
        wrong_version_at_5_rate=1.0 / 3.0,
        average_stale_documents_in_top_10=1.0 / 3.0,
        noise_at_10_rate=0.0,
        num_tasks=3,
    )
    report = build_report(run_metrics, results, {"strategy": "bm25", "top_k": 10})
    assert "## Notes on Common Failure Patterns" in report
    assert "Tasks returning a stale doc at rank 1: 1" in report
    assert "Tasks returning a stale doc lower in top-10: 2" in report


def test_report_aggregate_metrics_show_wrong_entity_rates():
    result = _result_with_stale("t1", at_1=True, at_10=True)
    run_metrics = RunMetrics(
        recall_at_5=0.0,
        recall_at_10=0.0,
        mrr_at_10=0.0,
        ndcg_at_10=0.0,
        forbidden_at_10_rate=0.0,
        wrong_version_at_10_rate=0.0,
        wrong_version_at_1_rate=0.0,
        wrong_version_at_3_rate=0.0,
        wrong_version_at_5_rate=0.0,
        average_stale_documents_in_top_10=0.0,
        noise_at_10_rate=0.0,
        wrong_entity_at_10_rate=0.5,
        wrong_entity_at_1_rate=0.5,
        wrong_entity_at_3_rate=0.5,
        wrong_entity_at_5_rate=0.5,
        average_wrong_entity_documents_in_top_10=0.5,
        num_tasks=1,
    )
    report = build_report(run_metrics, [result], {"strategy": "bm25", "top_k": 10})
    assert "## Aggregate Metrics" in report
    assert "Wrong-entity@10 rate: 0.500" in report
    assert "Wrong-entity@1 rate: 0.500" in report
    assert "Wrong-entity@3 rate: 0.500" in report
    assert "Wrong-entity@5 rate: 0.500" in report
    assert "Average wrong-entity documents in top-10: 0.500" in report


def test_report_failure_patterns_breaks_wrong_entity():
    from broker_retrieval_bench.retrieval.models import TaskMetrics

    result = TaskResult(
        task_id="t1",
        task_family="submission_context_assembly",
        line_of_business="professional_liability",
        query="q",
        top_k=10,
        retrieved_documents=[],
        metrics=TaskMetrics(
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
            has_wrong_entity_at_10=True,
            has_wrong_entity_at_1=True,
            has_wrong_entity_at_3=True,
            has_wrong_entity_at_5=True,
            wrong_entity_documents_in_top_10=1,
        ),
    )
    run_metrics = RunMetrics(
        recall_at_5=0.0,
        recall_at_10=0.0,
        mrr_at_10=0.0,
        ndcg_at_10=0.0,
        forbidden_at_10_rate=0.0,
        wrong_version_at_10_rate=0.0,
        wrong_version_at_1_rate=0.0,
        wrong_version_at_3_rate=0.0,
        wrong_version_at_5_rate=0.0,
        average_stale_documents_in_top_10=0.0,
        noise_at_10_rate=0.0,
        wrong_entity_at_10_rate=1.0,
        wrong_entity_at_1_rate=1.0,
        wrong_entity_at_3_rate=1.0,
        wrong_entity_at_5_rate=1.0,
        average_wrong_entity_documents_in_top_10=1.0,
        num_tasks=1,
    )
    report = build_report(run_metrics, [result], {"strategy": "bm25", "top_k": 10})
    assert "## Notes on Common Failure Patterns" in report
    assert "Tasks returning a wrong-entity doc: 1" in report
    assert "Tasks returning a wrong-entity doc at rank 1: 1" in report
    assert "Tasks returning a wrong-entity doc lower in top-10: 0" in report

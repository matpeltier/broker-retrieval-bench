from __future__ import annotations

from pathlib import Path

import yaml

from broker_retrieval_bench.gold.models import RetrievalTask
from broker_retrieval_bench.retrieval.metrics import aggregate, compute_task_metrics
from broker_retrieval_bench.retrieval.models import RetrievedDocument, TaskResult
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

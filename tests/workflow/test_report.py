import csv
import json
from pathlib import Path

import pytest

from broker_retrieval_bench.workflow.models import (
    SCORE_DIMENSIONS,
    ContextDocument,
    ContextLimits,
    ContextPackage,
    DroppedDocumentRef,
)
from broker_retrieval_bench.workflow.report import ReportError, generate_report
from broker_retrieval_bench.workflow.review import REVIEW_CSV_FIELDS, update_review_csv
from broker_retrieval_bench.workflow.runs import (
    create_workflow_run_dir,
    write_context_package,
    write_run_config,
)
from broker_retrieval_bench.workflow.config import WorkflowConfig


def _make_config() -> WorkflowConfig:
    return WorkflowConfig.from_env(
        {
            "OPENROUTER_API_KEY": "secret-key",
            "BROKER_EVAL_MODEL": "test/eval",
            "BROKER_JUDGE_MODEL": "test/judge",
        }
    )


def _make_package(task_id: str, dropped: int = 0, truncated: bool = False) -> ContextPackage:
    return ContextPackage(
        task_id=task_id,
        user_query=f"Query {task_id}",
        task_family="submission_context_assembly",
        line_of_business="professional_liability",
        documents=[
            ContextDocument(
                document_id=f"d_{task_id}",
                rank=1,
                retrieval_score=1.0,
                source_system="drive",
                document_type="policy",
                path=f"{task_id}.md",
                is_current_version=True,
                text=f"Text for {task_id}",
            )
        ],
        context_limits=ContextLimits(
            max_chars=60000,
            truncated=truncated,
            included_documents=1,
            dropped_documents=dropped,
        ),
    )


def _write_reviewed_csv(
    run_dir: Path, rows: list[dict[str, str]], header: list[str] = REVIEW_CSV_FIELDS
) -> None:
    csv_path = run_dir / "reviewed_scores.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=header, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def test_generate_report_computes_metrics_and_writes_files(tmp_path: Path) -> None:
    run_dir = create_workflow_run_dir(tmp_path / "runs")
    write_run_config(
        run_dir,
        _make_config(),
        retrieval_run_path="runs/retrieval/20260101T000000",
        workspace_dir="synthetic_workspace",
        top_k=8,
        created_at="2026-01-01T00:00:00+00:00",
    )
    write_context_package(run_dir, _make_package("task_a"))
    write_context_package(run_dir, _make_package("task_b", dropped=1, truncated=True))

    _write_reviewed_csv(
        run_dir,
        [
            {
                "task_id": "task_a",
                "task_family": "submission_context_assembly",
                "line_of_business": "professional_liability",
                **{dim: "5" for dim in SCORE_DIMENSIONS},
                "critical_failure": "false",
                "critical_failure_reason": "",
                "review_notes": "Great.",
                "review_status": "reviewed",
            },
            {
                "task_id": "task_b",
                "task_family": "submission_context_assembly",
                "line_of_business": "professional_liability",
                **{dim: "3" for dim in SCORE_DIMENSIONS},
                "critical_failure": "true",
                "critical_failure_reason": "Invented a fact.",
                "review_notes": "Problematic.",
                "review_status": "reviewed",
            },
            {
                "task_id": "task_c",
                "task_family": "submission_context_assembly",
                "line_of_business": "professional_liability",
                **{dim: "" for dim in SCORE_DIMENSIONS},
                "critical_failure": "false",
                "critical_failure_reason": "",
                "review_notes": "",
                "review_status": "needs_review",
            },
        ],
    )

    metrics = generate_report(run_dir)

    # Expected totals: task_a = 35, task_b = 21, average = 28.0
    assert metrics["count_total_tasks"] == 3
    assert metrics["count_reviewed_tasks"] == 2
    assert metrics["count_needs_review"] == 1
    assert metrics["average_total_score"] == 28.0
    for dim in SCORE_DIMENSIONS:
        assert metrics["average_score_by_dimension"][dim] == 4.0
    assert metrics["average_score_by_task_family"]["submission_context_assembly"] == 28.0
    assert metrics["average_score_by_line_of_business"]["professional_liability"] == 28.0
    assert metrics["critical_failure_rate"] == 0.5
    assert metrics["reviewed_task_ids"] == ["task_a", "task_b"]

    metrics_path = run_dir / "metrics.json"
    assert metrics_path.exists()
    loaded_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert loaded_metrics["average_total_score"] == 28.0

    scores_by_task_path = run_dir / "scores_by_task.csv"
    assert scores_by_task_path.exists()
    with scores_by_task_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 2
    totals = {row["task_id"]: int(row["total_score"]) for row in rows}
    assert totals == {"task_a": 35, "task_b": 21}

    scores_by_dimension_path = run_dir / "scores_by_dimension.csv"
    assert scores_by_dimension_path.exists()
    with scores_by_dimension_path.open("r", encoding="utf-8", newline="") as fh:
        dim_rows = list(csv.DictReader(fh))
    assert len(dim_rows) == len(SCORE_DIMENSIONS)
    assert [row["dimension"] for row in dim_rows] == list(SCORE_DIMENSIONS)
    assert all(float(row["average_score"]) == 4.0 for row in dim_rows)

    report_path = run_dir / "report.md"
    assert report_path.exists()
    report_text = report_path.read_text(encoding="utf-8")
    assert "## Workflow Run Configuration" in report_text
    assert "## Retrieval Run Source" in report_text
    assert "## Task Counts" in report_text
    assert "## Score Summary" in report_text
    assert "## Critical Failures" in report_text
    assert "## Common Failure Modes" in report_text
    assert "## Examples of Strong Outputs" in report_text
    assert "## Examples of Weak Outputs" in report_text
    assert "## Retrieval-to-Workflow Failure Notes" in report_text
    assert "task_b" in report_text
    assert "dropped_documents=1" in report_text


def test_generate_report_missing_csv_raises(tmp_path: Path) -> None:
    run_dir = create_workflow_run_dir(tmp_path / "runs")
    write_run_config(
        run_dir,
        _make_config(),
        retrieval_run_path="runs/retrieval/20260101T000000",
        workspace_dir="synthetic_workspace",
        top_k=8,
    )

    with pytest.raises(ReportError) as exc:
        generate_report(run_dir)

    assert "reviewed_scores.csv not found" in str(exc.value)


def test_generate_report_no_reviewed_rows_raises(tmp_path: Path) -> None:
    run_dir = create_workflow_run_dir(tmp_path / "runs")
    write_run_config(
        run_dir,
        _make_config(),
        retrieval_run_path="runs/retrieval/20260101T000000",
        workspace_dir="synthetic_workspace",
        top_k=8,
    )
    write_context_package(run_dir, _make_package("task_a"))
    update_review_csv(run_dir)

    with pytest.raises(ReportError) as exc:
        generate_report(run_dir)

    assert "no reviewed rows available" in str(exc.value)


def test_generate_report_invalid_numeric_raises(tmp_path: Path) -> None:
    run_dir = create_workflow_run_dir(tmp_path / "runs")
    write_run_config(
        run_dir,
        _make_config(),
        retrieval_run_path="runs/retrieval/20260101T000000",
        workspace_dir="synthetic_workspace",
        top_k=8,
    )

    row = {
        "task_id": "task_a",
        "task_family": "submission_context_assembly",
        "line_of_business": "professional_liability",
        **{dim: "5" for dim in SCORE_DIMENSIONS},
        "critical_failure": "false",
        "critical_failure_reason": "",
        "review_notes": "",
        "review_status": "reviewed",
    }
    row["field_extraction"] = "not_a_number"
    _write_reviewed_csv(run_dir, [row])

    with pytest.raises(ReportError) as exc:
        generate_report(run_dir)

    assert "task_a" in str(exc.value)
    assert "field_extraction" in str(exc.value)


def test_generate_report_links_dropped_gold_docs(tmp_path: Path) -> None:
    run_dir = create_workflow_run_dir(tmp_path / "runs")
    write_run_config(
        run_dir,
        _make_config(),
        retrieval_run_path="runs/retrieval/20260101T000000",
        workspace_dir="synthetic_workspace",
        top_k=8,
    )

    package = ContextPackage(
        task_id="task_a",
        user_query="Query A",
        task_family="submission_context_assembly",
        line_of_business="professional_liability",
        documents=[
            ContextDocument(
                document_id="d_a",
                rank=1,
                retrieval_score=1.0,
                source_system="drive",
                document_type="policy",
                path="a.md",
                is_current_version=True,
                text="Text for A",
            )
        ],
        context_limits=ContextLimits(
            max_chars=60000,
            truncated=True,
            included_documents=1,
            dropped_documents=1,
        ),
        dropped_document_refs=[
            DroppedDocumentRef(
                document_id="d_b",
                rank=2,
                retrieval_score=0.5,
                gold_label="required",
                source_system="drive",
                document_type="loss_run",
                path="b.md",
                is_current_version=True,
            )
        ],
    )
    write_context_package(run_dir, package)

    _write_reviewed_csv(
        run_dir,
        [
            {
                "task_id": "task_a",
                "task_family": "submission_context_assembly",
                "line_of_business": "professional_liability",
                **{dim: "5" for dim in SCORE_DIMENSIONS},
                "critical_failure": "false",
                "critical_failure_reason": "",
                "review_notes": "",
                "review_status": "reviewed",
            }
        ],
    )

    generate_report(run_dir)

    report_text = (run_dir / "report.md").read_text(encoding="utf-8")
    assert "## Retrieval-to-Workflow Failure Notes" in report_text
    assert "dropped gold-labelled doc d_b" in report_text
    assert "label=required" in report_text
    assert "rank=2" in report_text
    assert "type=loss_run" in report_text
    assert "dropped_documents=1" in report_text

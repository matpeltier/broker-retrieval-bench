import csv
from pathlib import Path

import pytest

from broker_retrieval_bench.workflow.models import (
    SCORE_DIMENSIONS,
    ContextDocument,
    ContextLimits,
    ContextPackage,
    JudgeSuggestion,
)
from broker_retrieval_bench.workflow.review import REVIEW_CSV_FIELDS, ReviewError, update_review_csv
from broker_retrieval_bench.workflow.runs import (
    create_workflow_run_dir,
    write_context_package,
    write_judge_suggestion,
)


def _make_package(task_id: str) -> ContextPackage:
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
            truncated=False,
            included_documents=1,
            dropped_documents=0,
        ),
    )


def _make_suggestion(task_id: str) -> JudgeSuggestion:
    return JudgeSuggestion(
        task_id=task_id,
        suggested_scores={dim: 3 for dim in SCORE_DIMENSIONS},
        critical_failure=False,
        critical_failure_reason="",
        rationale="Looks reasonable.",
        review_required=True,
    )


def test_update_review_csv_creates_csv_with_expected_columns(tmp_path: Path) -> None:
    run_dir = create_workflow_run_dir(tmp_path / "runs")
    package = _make_package("task_a")
    write_context_package(run_dir, package)
    write_judge_suggestion(run_dir, _make_suggestion("task_a"))

    csv_path = update_review_csv(run_dir)

    assert csv_path == run_dir / "reviewed_scores.csv"
    text = csv_path.read_text(encoding="utf-8")
    lines = text.strip().splitlines()
    assert lines[0].split(",") == REVIEW_CSV_FIELDS

    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1
    assert rows[0]["task_id"] == "task_a"
    assert rows[0]["review_status"] == "suggested"
    for dimension in SCORE_DIMENSIONS:
        assert rows[0][dimension] == "3"


def test_update_review_csv_prefills_from_suggestion_and_marks_missing(tmp_path: Path) -> None:
    run_dir = create_workflow_run_dir(tmp_path / "runs")
    write_context_package(run_dir, _make_package("task_with_suggestion"))
    write_judge_suggestion(run_dir, _make_suggestion("task_with_suggestion"))
    write_context_package(run_dir, _make_package("task_without_suggestion"))

    csv_path = update_review_csv(run_dir)

    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        rows = {row["task_id"]: row for row in csv.DictReader(fh)}

    assert rows["task_with_suggestion"]["review_status"] == "suggested"
    assert rows["task_with_suggestion"]["field_extraction"] == "3"
    assert rows["task_with_suggestion"]["critical_failure"] == "false"

    assert rows["task_without_suggestion"]["review_status"] == "needs_review"
    assert rows["task_without_suggestion"]["field_extraction"] == ""
    assert rows["task_without_suggestion"]["critical_failure"] == "false"


def test_update_review_csv_is_idempotent(tmp_path: Path) -> None:
    run_dir = create_workflow_run_dir(tmp_path / "runs")
    write_context_package(run_dir, _make_package("task_a"))
    write_judge_suggestion(run_dir, _make_suggestion("task_a"))

    first_path = update_review_csv(run_dir)
    first_text = first_path.read_text(encoding="utf-8")

    second_path = update_review_csv(run_dir)
    second_text = second_path.read_text(encoding="utf-8")

    assert first_text == second_text


def test_update_review_csv_preserves_reviewed_rows_and_adds_new(tmp_path: Path) -> None:
    run_dir = create_workflow_run_dir(tmp_path / "runs")
    write_context_package(run_dir, _make_package("task_a"))
    write_context_package(run_dir, _make_package("task_b"))

    csv_path = run_dir / "reviewed_scores.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=REVIEW_CSV_FIELDS)
        writer.writeheader()
        writer.writerow(
            {
                "task_id": "task_a",
                "task_family": "submission_context_assembly",
                "line_of_business": "professional_liability",
                **{dim: "5" for dim in SCORE_DIMENSIONS},
                "critical_failure": "false",
                "critical_failure_reason": "",
                "review_notes": "Human review note",
                "review_status": "reviewed",
            }
        )

    update_review_csv(run_dir)

    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        rows = {row["task_id"]: row for row in csv.DictReader(fh)}

    assert rows["task_a"]["review_status"] == "reviewed"
    assert rows["task_a"]["review_notes"] == "Human review note"
    assert rows["task_a"]["field_extraction"] == "5"

    assert rows["task_b"]["review_status"] == "needs_review"
    assert rows["task_b"]["field_extraction"] == ""


def test_update_review_csv_orders_rows_by_task_id(tmp_path: Path) -> None:
    run_dir = create_workflow_run_dir(tmp_path / "runs")
    for task_id in ("task_z", "task_a", "task_m"):
        write_context_package(run_dir, _make_package(task_id))

    update_review_csv(run_dir)

    csv_path = run_dir / "reviewed_scores.csv"
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))

    assert [row["task_id"] for row in rows] == ["task_a", "task_m", "task_z"]


def test_update_review_csv_missing_context_packages_raises(tmp_path: Path) -> None:
    run_dir = create_workflow_run_dir(tmp_path / "runs")
    with pytest.raises(ReviewError):
        update_review_csv(run_dir)

"""Human-review CSV creation and update helpers."""
from __future__ import annotations

import csv
from pathlib import Path

from broker_retrieval_bench.workflow.models import SCORE_DIMENSIONS
from broker_retrieval_bench.workflow.runs import (
    WorkflowRunError,
    iter_context_packages,
    iter_judge_suggestions,
)

REVIEW_CSV_FIELDS = [
    "task_id",
    "task_family",
    "line_of_business",
    *SCORE_DIMENSIONS,
    "critical_failure",
    "critical_failure_reason",
    "review_notes",
    "review_status",
]


class ReviewError(Exception):
    """Raised when the review CSV cannot be created or updated."""


def update_review_csv(run_dir: Path) -> Path:
    """Create or update ``reviewed_scores.csv`` in ``run_dir``.

    Context packages are the source of truth for task metadata. Existing rows
    in ``reviewed_scores.csv`` are preserved verbatim (human edits are sacred).
    New rows are appended for any task id that does not already appear in the
    CSV. New rows are pre-filled from judge suggestions when available
    (``review_status`` set to ``suggested``); otherwise they are created as
    ``needs_review`` with empty scores.

    Boolean values are written as lowercase ``"true"``/``"false"`` strings.
    Empty score cells are written as blank strings.

    Args:
        run_dir: Workflow run directory.

    Returns:
        Path to the written ``reviewed_scores.csv``.

    Raises:
        ReviewError: If context packages cannot be loaded or no packages exist.
    """
    try:
        packages = list(iter_context_packages(run_dir))
    except WorkflowRunError as exc:
        raise ReviewError(f"cannot load context packages: {exc}") from exc

    if not packages:
        raise ReviewError(f"no context packages found in {run_dir}")

    suggestions = {
        suggestion.task_id: suggestion
        for suggestion in iter_judge_suggestions(run_dir)
    }

    csv_path = run_dir / "reviewed_scores.csv"
    existing_rows: dict[str, dict[str, str]] = {}
    if csv_path.exists():
        with csv_path.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                task_id = row.get("task_id")
                if task_id:
                    existing_rows[task_id] = row

    new_rows: list[dict[str, str]] = []
    for package in packages:
        task_id = package.task_id
        if task_id in existing_rows:
            continue

        suggestion = suggestions.get(task_id)
        row: dict[str, str] = {
            "task_id": task_id,
            "task_family": package.task_family,
            "line_of_business": package.line_of_business,
        }

        if suggestion is not None:
            for dimension in SCORE_DIMENSIONS:
                row[dimension] = str(suggestion.suggested_scores[dimension])
            row["critical_failure"] = "true" if suggestion.critical_failure else "false"
            row["critical_failure_reason"] = suggestion.critical_failure_reason
            row["review_notes"] = suggestion.rationale
            row["review_status"] = "suggested"
        else:
            for dimension in SCORE_DIMENSIONS:
                row[dimension] = ""
            row["critical_failure"] = "false"
            row["critical_failure_reason"] = ""
            row["review_notes"] = ""
            row["review_status"] = "needs_review"

        new_rows.append(row)

    all_rows = list(existing_rows.values()) + new_rows
    all_rows.sort(key=lambda r: r["task_id"])

    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=REVIEW_CSV_FIELDS, extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(all_rows)

    return csv_path

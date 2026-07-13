"""Workflow evaluation report generation."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from broker_retrieval_bench.workflow.models import SCORE_DIMENSIONS
from broker_retrieval_bench.workflow.runs import (
    WorkflowRunError,
    iter_context_packages,
    read_run_config,
)


class ReportError(Exception):
    """Raised when a report cannot be generated from reviewed scores."""


def generate_report(run_dir: Path) -> dict[str, Any]:
    """Generate metrics, score CSVs, and a human-readable report.

    Only rows with ``review_status == "reviewed"`` are used for scoring.

    Args:
        run_dir: Workflow run directory containing ``config.yaml`` and
            ``reviewed_scores.csv``.

    Returns:
        The computed metrics dictionary.

    Raises:
        ReportError: If required files are missing, no reviewed rows exist, or
            reviewed scores contain invalid numeric values.
    """
    try:
        config = read_run_config(run_dir)
    except WorkflowRunError as exc:
        raise ReportError(f"cannot read run config: {exc}") from exc

    csv_path = run_dir / "reviewed_scores.csv"
    if not csv_path.exists():
        raise ReportError(f"reviewed_scores.csv not found in {run_dir}")

    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        all_rows = list(csv.DictReader(fh))

    reviewed_rows = [row for row in all_rows if row.get("review_status") == "reviewed"]
    if not reviewed_rows:
        raise ReportError("no reviewed rows available")

    totals: list[int] = []
    by_dimension: dict[str, list[int]] = {dim: [] for dim in SCORE_DIMENSIONS}
    by_family: dict[str, list[int]] = {}
    by_lob: dict[str, list[int]] = {}
    critical_failure_ids: list[tuple[str, str]] = []

    for row in reviewed_rows:
        task_id = row["task_id"]
        task_total = 0
        for dimension in SCORE_DIMENSIONS:
            raw_value = row.get(dimension, "").strip()
            try:
                score = int(raw_value)
            except ValueError as exc:
                raise ReportError(
                    f"invalid numeric value for {dimension} in task {task_id}: {raw_value!r}"
                ) from exc
            if not 0 <= score <= 5:
                raise ReportError(
                    f"invalid numeric value for {dimension} in task {task_id}: {score} (must be 0-5)"
                )
            task_total += score
            by_dimension[dimension].append(score)

        totals.append(task_total)

        family = row.get("task_family", "")
        by_family.setdefault(family, []).append(task_total)

        lob = row.get("line_of_business", "")
        by_lob.setdefault(lob, []).append(task_total)

        if row.get("critical_failure", "").strip().lower() == "true":
            reason = row.get("critical_failure_reason", "").strip()
            critical_failure_ids.append((task_id, reason))

    def _mean(values: list[int]) -> float:
        if not values:
            return 0.0
        return sum(values) / len(values)

    average_total_score = _mean(totals)
    average_score_by_dimension = {
        dim: _mean(scores) for dim, scores in by_dimension.items()
    }
    average_score_by_task_family = {
        family: _mean(scores) for family, scores in by_family.items()
    }
    average_score_by_line_of_business = {
        lob: _mean(scores) for lob, scores in by_lob.items()
    }
    critical_failure_rate = len(critical_failure_ids) / len(reviewed_rows)

    metrics: dict[str, Any] = {
        "average_total_score": average_total_score,
        "average_score_by_dimension": average_score_by_dimension,
        "average_score_by_task_family": average_score_by_task_family,
        "average_score_by_line_of_business": average_score_by_line_of_business,
        "critical_failure_rate": critical_failure_rate,
        "count_reviewed_tasks": len(reviewed_rows),
        "count_needs_review": sum(
            1 for row in all_rows if row.get("review_status") == "needs_review"
        ),
        "count_total_tasks": len(all_rows),
        "reviewed_task_ids": [row["task_id"] for row in reviewed_rows],
    }

    _write_metrics_json(run_dir, metrics)
    _write_scores_by_task_csv(run_dir, reviewed_rows, totals)
    _write_scores_by_dimension_csv(run_dir, average_score_by_dimension)
    _write_report_md(run_dir, config, metrics, reviewed_rows, totals, critical_failure_ids)

    return metrics


def _write_metrics_json(run_dir: Path, metrics: dict[str, Any]) -> None:
    path = run_dir / "metrics.json"
    path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")


def _write_scores_by_task_csv(
    run_dir: Path, reviewed_rows: list[dict[str, str]], totals: list[int]
) -> None:
    fieldnames = [
        "task_id",
        "task_family",
        "line_of_business",
        *SCORE_DIMENSIONS,
        "total_score",
        "critical_failure",
    ]
    path = run_dir / "scores_by_task.csv"
    rows = []
    for row, total in zip(reviewed_rows, totals):
        rows.append(
            {
                "task_id": row["task_id"],
                "task_family": row.get("task_family", ""),
                "line_of_business": row.get("line_of_business", ""),
                **{dim: row.get(dim, "") for dim in SCORE_DIMENSIONS},
                "total_score": total,
                "critical_failure": row.get("critical_failure", ""),
            }
        )
    rows.sort(key=lambda r: r["task_id"])

    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_scores_by_dimension_csv(
    run_dir: Path, averages: dict[str, float]
) -> None:
    path = run_dir / "scores_by_dimension.csv"
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["dimension", "average_score"])
        writer.writeheader()
        for dimension in SCORE_DIMENSIONS:
            writer.writerow(
                {"dimension": dimension, "average_score": averages[dimension]}
            )


def _write_report_md(
    run_dir: Path,
    config: dict[str, Any],
    metrics: dict[str, Any],
    reviewed_rows: list[dict[str, str]],
    totals: list[int],
    critical_failure_ids: list[tuple[str, str]],
) -> None:
    path = run_dir / "report.md"

    eval_model = config.get("eval_model", "unknown")
    judge_model = config.get("judge_model", "unknown")
    top_k = config.get("top_k", "unknown")
    max_context_chars = config.get("max_context_chars")
    retrieval_run_path = config.get("retrieval_run_path", "unknown")

    # Build task-id -> total map for examples.
    task_totals = {
        row["task_id"]: total for row, total in zip(reviewed_rows, totals)
    }
    sorted_by_total = sorted(task_totals.items(), key=lambda item: item[1])

    lines: list[str] = [
        "# Workflow Evaluation Report",
        "",
        "## Workflow Run Configuration",
        "",
        f"- **eval_model**: {eval_model}",
        f"- **judge_model**: {judge_model}",
        f"- **top_k**: {top_k}",
    ]
    if max_context_chars is not None:
        lines.append(f"- **max_context_chars**: {max_context_chars}")
    lines.extend(
        [
            "",
            "## Retrieval Run Source",
            "",
            f"- {retrieval_run_path}",
            "",
            "## Task Counts",
            "",
            f"- **Total tasks**: {metrics['count_total_tasks']}",
            f"- **Reviewed tasks**: {metrics['count_reviewed_tasks']}",
            f"- **Tasks needing review**: {metrics['count_needs_review']}",
            "",
            "## Score Summary",
            "",
            f"- **Average total score**: {metrics['average_total_score']:.2f} / 35",
            "",
            "### Average Score by Dimension",
            "",
            "| Dimension | Average Score |",
            "| --- | --- |",
        ]
    )
    for dimension in SCORE_DIMENSIONS:
        lines.append(
            f"| {dimension} | {metrics['average_score_by_dimension'][dimension]:.2f} |"
        )

    lines.extend(
        [
            "",
            "### Average Total Score by Task Family",
            "",
            "| Task Family | Average Total Score |",
            "| --- | --- |",
        ]
    )
    for family in sorted(metrics["average_score_by_task_family"]):
        lines.append(
            f"| {family} | {metrics['average_score_by_task_family'][family]:.2f} |"
        )

    lines.extend(
        [
            "",
            "### Average Total Score by Line of Business",
            "",
            "| Line of Business | Average Total Score |",
            "| --- | --- |",
        ]
    )
    for lob in sorted(metrics["average_score_by_line_of_business"]):
        lines.append(
            f"| {lob} | {metrics['average_score_by_line_of_business'][lob]:.2f} |"
        )

    lines.extend(
        [
            "",
            "## Critical Failures",
            "",
            f"- **Count**: {len(critical_failure_ids)}",
            f"- **Rate**: {metrics['critical_failure_rate']:.2%}",
            "",
        ]
    )
    if critical_failure_ids:
        lines.append("| Task ID | Reason |")
        lines.append("| --- | --- |")
        for task_id, reason in critical_failure_ids:
            lines.append(f"| {task_id} | {reason or '(no reason provided)'} |")
    else:
        lines.append("No critical failures recorded.")

    # Weakest dimensions heuristic.
    sorted_dims = sorted(
        metrics["average_score_by_dimension"].items(), key=lambda item: item[1]
    )
    weakest_dims = [dim for dim, _ in sorted_dims[:3]]
    lines.extend(
        [
            "",
            "## Common Failure Modes",
            "",
            "The weakest dimensions (lowest average scores) were:",
            "",
        ]
    )
    for dim in weakest_dims:
        lines.append(
            f"- **{dim}**: {metrics['average_score_by_dimension'][dim]:.2f}"
        )

    lines.extend(
        [
            "",
            "## Examples of Strong Outputs",
            "",
        ]
    )
    strong = sorted_by_total[-2:][::-1]
    if strong:
        for task_id, total in strong:
            family = next(
                row.get("task_family", "") for row in reviewed_rows if row["task_id"] == task_id
            )
            lines.append(f"- **{task_id}**: total {total}/35 ({family})")
    else:
        lines.append("No reviewed tasks available.")

    lines.extend(
        [
            "",
            "## Examples of Weak Outputs",
            "",
        ]
    )
    if critical_failure_ids:
        for task_id, reason in critical_failure_ids:
            total = task_totals.get(task_id, "N/A")
            lines.append(
                f"- **{task_id}**: total {total}/35 (critical failure: {reason or '(no reason provided)'})"
            )
    weak = sorted_by_total[:2]
    if not critical_failure_ids and weak:
        for task_id, total in weak:
            family = next(
                row.get("task_family", "") for row in reviewed_rows if row["task_id"] == task_id
            )
            lines.append(f"- **{task_id}**: total {total}/35 ({family})")
    elif weak:
        # Also include bottom two if they are not already listed as critical failures.
        already = {task_id for task_id, _ in critical_failure_ids}
        for task_id, total in weak:
            if task_id not in already:
                family = next(
                    row.get("task_family", "")
                    for row in reviewed_rows
                    if row["task_id"] == task_id
                )
                lines.append(f"- **{task_id}**: total {total}/35 ({family})")

    lines.extend(
        [
            "",
            "## Retrieval-to-Workflow Failure Notes",
            "",
        ]
    )
    truncation_notes: list[str] = []
    try:
        for package in iter_context_packages(run_dir):
            limits = package.context_limits
            if limits.truncated or limits.dropped_documents > 0:
                truncation_notes.append(
                    f"- **{package.task_id}**: context truncated "
                    f"(dropped_documents={limits.dropped_documents}, "
                    f"included_documents={limits.included_documents})"
                )
            for ref in package.dropped_document_refs:
                if ref.gold_label in {"required", "supporting", "forbidden"}:
                    truncation_notes.append(
                        f"- **{package.task_id}**: dropped gold-labelled doc "
                        f"{ref.document_id} (label={ref.gold_label}, "
                        f"rank={ref.rank}, type={ref.document_type})"
                    )
    except WorkflowRunError:
        truncation_notes.append("Context packages not available for truncation analysis.")

    if truncation_notes:
        lines.extend(truncation_notes)
    else:
        lines.append("No context truncation detected.")

    path.write_text("\n".join(lines), encoding="utf-8")

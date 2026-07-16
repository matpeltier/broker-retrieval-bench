"""Compare multiple retrieval runs and emit a structured report."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import yaml

from broker_retrieval_bench.retrieval.metrics import _is_wrong_entity_doc
from broker_retrieval_bench.retrieval.models import RunMetrics, TaskResult

__all__ = ["ComparisonError", "compare_runs", "load_run"]


class ComparisonError(Exception):
    """Raised when a run cannot be loaded or compared."""


_METRIC_FIELDS = [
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
]


def load_run(run_dir: Path) -> tuple[dict, RunMetrics, list[TaskResult]]:
    """Load a single retrieval run directory.

    Returns the run config, aggregate metrics, and per-task results.
    Raises ``ComparisonError`` if required files are missing or malformed.
    """
    if not run_dir.exists():
        raise ComparisonError(f"Run directory not found: {run_dir}")
    if not run_dir.is_dir():
        raise ComparisonError(f"Run path is not a directory: {run_dir}")

    config_path = run_dir / "config.yaml"
    metrics_path = run_dir / "metrics.json"
    results_path = run_dir / "results.jsonl"

    if not config_path.exists():
        raise ComparisonError(f"Missing config.yaml in {run_dir}")
    if not metrics_path.exists():
        raise ComparisonError(f"Missing metrics.json in {run_dir}")
    if not results_path.exists():
        raise ComparisonError(f"Missing results.jsonl in {run_dir}")

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or config.get("strategy") is None:
        raise ComparisonError(
            f"Unidentifiable strategy in {config_path}: missing 'strategy' key"
        )

    metrics = RunMetrics.model_validate_json(
        metrics_path.read_text(encoding="utf-8")
    )

    results: list[TaskResult] = []
    for line in results_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        results.append(TaskResult.model_validate_json(line))

    return config, metrics, results


def _metric_row(metrics: RunMetrics) -> dict[str, float]:
    return {field: getattr(metrics, field) for field in _METRIC_FIELDS}


def _results_by_task_id(results: list[TaskResult]) -> dict[str, TaskResult]:
    return {result.task_id: result for result in results}


def _top10_doc_ids_with_label(result: TaskResult, label: str) -> set[str]:
    return {
        doc.document_id
        for doc in result.retrieved_documents[:10]
        if doc.label == label
    }


def _vector_baseline_analysis(
    vector_results: list[TaskResult],
    baseline_results: list[TaskResult],
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]]]:
    """Return (found_required, introduced_forbidden, introduced_noise) deltas."""
    baseline_by_id = _results_by_task_id(baseline_results)
    found_required: list[dict[str, str]] = []
    introduced_forbidden: list[dict[str, str]] = []
    introduced_noise: list[dict[str, str]] = []

    for vector_result in vector_results:
        task_id = vector_result.task_id
        base_result = baseline_by_id.get(task_id)
        if base_result is None:
            continue

        vector_required = _top10_doc_ids_with_label(vector_result, "required")
        baseline_required = _top10_doc_ids_with_label(base_result, "required")
        for doc_id in sorted(vector_required - baseline_required):
            found_required.append({"task_id": task_id, "doc_id": doc_id})

        vector_forbidden = _top10_doc_ids_with_label(vector_result, "forbidden")
        baseline_forbidden = _top10_doc_ids_with_label(base_result, "forbidden")
        for doc_id in sorted(vector_forbidden - baseline_forbidden):
            introduced_forbidden.append({"task_id": task_id, "doc_id": doc_id})

        vector_noise = _top10_doc_ids_with_label(vector_result, "distractor")
        baseline_noise = _top10_doc_ids_with_label(base_result, "distractor")
        for doc_id in sorted(vector_noise - baseline_noise):
            introduced_noise.append({"task_id": task_id, "doc_id": doc_id})

    return found_required, introduced_forbidden, introduced_noise


def compare_runs(run_dirs: list[Path], dest_dir: Path) -> Path:
    """Compare two or more retrieval runs and write artifacts to ``dest_dir``.

    Writes ``comparison.json``, ``comparison.md``, and ``task_deltas.csv``.
    Returns the destination directory.
    """
    if len(run_dirs) < 2:
        raise ComparisonError("compare_runs requires at least two run directories.")

    loaded: list[tuple[dict, RunMetrics, list[TaskResult]]] = [
        load_run(run_dir) for run_dir in run_dirs
    ]

    strategies = [config["strategy"] for config, _, _ in loaded]
    baseline_idx = next(
        (i for i, strategy in enumerate(strategies) if strategy == "bm25"), None
    )
    baseline: tuple[dict, RunMetrics, list[TaskResult]] | None = (
        loaded[baseline_idx] if baseline_idx is not None else None
    )

    metric_table = {
        config["strategy"]: _metric_row(metrics) for config, metrics, _ in loaded
    }

    deltas: dict[str, dict[str, float]] = {}
    per_task_deltas: dict[str, dict[str, list[dict[str, Any]]]] = {}
    vector_found_required_bm25_missed: list[dict[str, str]] = []
    vector_introduced_forbidden: list[dict[str, str]] = []
    vector_introduced_noise: list[dict[str, str]] = []

    if baseline is not None:
        base_config, base_metrics, base_results = baseline
        base_by_id = _results_by_task_id(base_results)

        for config, metrics, _ in loaded:
            strategy = config["strategy"]
            if strategy == "bm25":
                continue
            deltas[strategy] = {
                field: getattr(metrics, field) - getattr(base_metrics, field)
                for field in _METRIC_FIELDS
            }

        for config, _, results in loaded:
            strategy = config["strategy"]
            if strategy == "bm25":
                continue
            improved: list[dict[str, Any]] = []
            degraded: list[dict[str, Any]] = []
            unchanged: list[dict[str, Any]] = []
            for result in results:
                base_result = base_by_id.get(result.task_id)
                if base_result is None:
                    continue
                baseline_recall = base_result.metrics.recall_at_10
                strategy_recall = result.metrics.recall_at_10
                delta = strategy_recall - baseline_recall
                entry = {
                    "task_id": result.task_id,
                    "family": result.task_family,
                    "baseline_recall_at_10": baseline_recall,
                    "strategy_recall_at_10": strategy_recall,
                    "delta": delta,
                    "baseline_wrong_version_at_1": int(base_result.metrics.has_wrong_version_at_1),
                    "strategy_wrong_version_at_1": int(result.metrics.has_wrong_version_at_1),
                    "baseline_stale_in_top_10": base_result.metrics.stale_documents_in_top_10,
                    "strategy_stale_in_top_10": result.metrics.stale_documents_in_top_10,
                    "baseline_wrong_entity_at_1": int(base_result.metrics.has_wrong_entity_at_1),
                    "strategy_wrong_entity_at_1": int(result.metrics.has_wrong_entity_at_1),
                    "baseline_wrong_entity_in_top_10": base_result.metrics.wrong_entity_documents_in_top_10,
                    "strategy_wrong_entity_in_top_10": result.metrics.wrong_entity_documents_in_top_10,
                }
                if delta > 0:
                    improved.append(entry)
                elif delta < 0:
                    degraded.append(entry)
                else:
                    unchanged.append(entry)
            per_task_deltas[strategy] = {
                "improved": improved,
                "degraded": degraded,
                "unchanged": unchanged,
            }

        vector_runs = [
            results for config, _, results in loaded if config["strategy"] == "vector"
        ]
        if vector_runs:
            (
                vector_found_required_bm25_missed,
                vector_introduced_forbidden,
                vector_introduced_noise,
            ) = _vector_baseline_analysis(vector_runs[0], base_results)

    by_family = {
        config["strategy"]: metrics.by_family for config, metrics, _ in loaded
    }
    by_line_of_business = {
        config["strategy"]: metrics.by_line_of_business for config, metrics, _ in loaded
    }

    stale_by_strategy: dict[str, dict[str, list[dict[str, str]]]] = {}
    wrong_entity_by_strategy: dict[str, dict[str, list[dict[str, str]]]] = {}
    for config, _, results in loaded:
        strategy = config["strategy"]
        stale_at_1: list[dict[str, str]] = []
        stale_elsewhere: list[dict[str, str]] = []
        wrong_entity_at_1: list[dict[str, str]] = []
        wrong_entity_elsewhere: list[dict[str, str]] = []
        for result in results:
            if result.metrics.has_wrong_version_at_1:
                stale_at_1.append(
                    {"task_id": result.task_id, "family": result.task_family}
                )
            elif result.metrics.has_wrong_version_at_10:
                stale_elsewhere.append(
                    {"task_id": result.task_id, "family": result.task_family}
                )
            if result.metrics.has_wrong_entity_at_1:
                first_we = next(
                    (
                        {
                            "task_id": result.task_id,
                            "family": result.task_family,
                            "document_id": doc.document_id,
                            "document_type": doc.document_type,
                            "line_of_business": doc.line_of_business or result.line_of_business,
                            "rank": str(doc.rank),
                        }
                        for doc in result.retrieved_documents
                        if _is_wrong_entity_doc(doc)
                    ),
                    None,
                )
                if first_we:
                    wrong_entity_at_1.append(first_we)
            elif result.metrics.has_wrong_entity_at_10:
                first_we = next(
                    (
                        {
                            "task_id": result.task_id,
                            "family": result.task_family,
                            "document_id": doc.document_id,
                            "document_type": doc.document_type,
                            "line_of_business": doc.line_of_business or result.line_of_business,
                            "rank": str(doc.rank),
                        }
                        for doc in result.retrieved_documents
                        if _is_wrong_entity_doc(doc)
                    ),
                    None,
                )
                if first_we:
                    wrong_entity_elsewhere.append(first_we)
        stale_by_strategy[strategy] = {
            "stale_at_1": stale_at_1,
            "stale_elsewhere": stale_elsewhere,
        }
        wrong_entity_by_strategy[strategy] = {
            "wrong_entity_at_1": wrong_entity_at_1,
            "wrong_entity_elsewhere": wrong_entity_elsewhere,
        }

    dest_dir.mkdir(parents=True, exist_ok=True)

    comparison: dict[str, Any] = {
        "metric_table": metric_table,
        "deltas": deltas,
        "per_task_deltas": per_task_deltas,
        "vector_found_required_bm25_missed": vector_found_required_bm25_missed,
        "vector_introduced_forbidden": vector_introduced_forbidden,
        "vector_introduced_noise": vector_introduced_noise,
        "by_family": by_family,
        "by_line_of_business": by_line_of_business,
    }
    (dest_dir / "comparison.json").write_text(
        json.dumps(comparison, indent=2), encoding="utf-8"
    )

    _write_markdown(
        dest_dir / "comparison.md",
        strategies,
        metric_table,
        deltas,
        per_task_deltas,
        vector_found_required_bm25_missed,
        vector_introduced_forbidden,
        vector_introduced_noise,
        by_family,
        by_line_of_business,
        baseline is not None,
        stale_by_strategy,
        wrong_entity_by_strategy,
    )

    _write_task_deltas_csv(dest_dir / "task_deltas.csv", per_task_deltas)

    return dest_dir


def _write_markdown(
    path: Path,
    strategies: list[str],
    metric_table: dict[str, dict[str, float]],
    deltas: dict[str, dict[str, float]],
    per_task_deltas: dict[str, dict[str, list[dict[str, Any]]]],
    vector_found_required_bm25_missed: list[dict[str, str]],
    vector_introduced_forbidden: list[dict[str, str]],
    vector_introduced_noise: list[dict[str, str]],
    by_family: dict[str, dict[str, dict[str, float]]],
    by_line_of_business: dict[str, dict[str, dict[str, float]]],
    has_baseline: bool,
    stale_by_strategy: dict[str, dict[str, list[dict[str, str]]]] | None = None,
    wrong_entity_by_strategy: dict[str, dict[str, list[dict[str, str]]]] | None = None,
) -> None:
    lines: list[str] = ["# Retrieval Run Comparison", ""]

    lines.extend(["## Overall Metric Table", ""])
    lines.append("| metric | " + " | ".join(strategies) + " |")
    lines.append("|" + "---|" * (len(strategies) + 1))
    for field in _METRIC_FIELDS:
        row = f"| {field} |"
        for strategy in strategies:
            row += f" {metric_table[strategy][field]:.4f} |"
        lines.append(row)
    lines.append("")

    if has_baseline and deltas:
        lines.extend(["## Deltas vs BM25 Baseline", ""])
        non_baseline = [s for s in strategies if s != "bm25"]
        lines.append("| metric | " + " | ".join(non_baseline) + " |")
        lines.append("|" + "---|" * (len(non_baseline) + 1))
        for field in _METRIC_FIELDS:
            row = f"| {field} |"
            for strategy in non_baseline:
                row += f" {deltas[strategy][field]:+.4f} |"
            lines.append(row)
        lines.append("")

    if per_task_deltas:
        lines.extend(["## Per-Task Recall@10 Changes", ""])
        for strategy, buckets in per_task_deltas.items():
            lines.append(f"### {strategy}")
            for label, entries in buckets.items():
                lines.append(f"**{label}**: {len(entries)} task(s)")
                if entries:
                    sorted_entries = sorted(
                        entries, key=lambda e: abs(e["delta"]), reverse=True
                    )[:10]
                    for entry in sorted_entries:
                        lines.append(
                            f"- {entry['task_id']} ({entry['family']}): "
                            f"baseline={entry['baseline_recall_at_10']:.4f}, "
                            f"{strategy}={entry['strategy_recall_at_10']:.4f}, "
                            f"delta={entry['delta']:+.4f}"
                        )
            lines.append("")

    lines.extend(["## Vector Found Required (BM25 Missed)", ""])
    if vector_found_required_bm25_missed:
        for item in vector_found_required_bm25_missed:
            lines.append(f"- {item['task_id']}: {item['doc_id']}")
    else:
        lines.append("_No required documents found by vector that BM25 missed._")
    lines.append("")

    lines.extend(["## Vector Introduced Forbidden", ""])
    if vector_introduced_forbidden:
        for item in vector_introduced_forbidden:
            lines.append(f"- {item['task_id']}: {item['doc_id']}")
    else:
        lines.append("_No forbidden documents introduced by vector._")
    lines.append("")

    lines.extend(["## Vector Introduced Noise", ""])
    if vector_introduced_noise:
        for item in vector_introduced_noise:
            lines.append(f"- {item['task_id']}: {item['doc_id']}")
    else:
        lines.append("_No noise documents introduced by vector._")
    lines.append("")

    lines.extend(["## Stale-Version-At-Rank-1 vs Stale-Elsewhere", ""])
    stale_by_strategy = stale_by_strategy or {}
    for strategy in strategies:
        lines.append(f"### {strategy}")
        buckets = stale_by_strategy.get(strategy, {"stale_at_1": [], "stale_elsewhere": []})
        stale_at_1 = buckets.get("stale_at_1", [])
        stale_elsewhere = buckets.get("stale_elsewhere", [])
        lines.append(f"**Stale at rank 1 ({len(stale_at_1)}):**")
        if stale_at_1:
            for item in sorted(stale_at_1, key=lambda x: x["task_id"]):
                lines.append(f"- {item['task_id']} ({item['family']})")
        else:
            lines.append("- _(none)_")
        lines.append(f"**Stale elsewhere in top-10 ({len(stale_elsewhere)}):**")
        if stale_elsewhere:
            for item in sorted(stale_elsewhere, key=lambda x: x["task_id"]):
                lines.append(f"- {item['task_id']} ({item['family']})")
        else:
            lines.append("- _(none)_")
        lines.append("")

    lines.extend(["## Wrong-Entity-At-Rank-1 vs Wrong-Entity-Elsewhere", ""])
    wrong_entity_by_strategy = wrong_entity_by_strategy or {}
    for strategy in strategies:
        lines.append(f"### {strategy}")
        buckets = wrong_entity_by_strategy.get(
            strategy, {"wrong_entity_at_1": [], "wrong_entity_elsewhere": []}
        )
        wrong_entity_at_1 = buckets.get("wrong_entity_at_1", [])
        wrong_entity_elsewhere = buckets.get("wrong_entity_elsewhere", [])
        lines.append(f"**Wrong entity at rank 1 ({len(wrong_entity_at_1)}):**")
        if wrong_entity_at_1:
            for item in sorted(wrong_entity_at_1, key=lambda x: x["task_id"]):
                lines.append(
                    f"- {item['task_id']} ({item['family']}) — {item['document_id']} "
                    f"({item['document_type']}, {item['line_of_business']}, rank {item['rank']})"
                )
        else:
            lines.append("- _(none)_")
        lines.append(f"**Wrong entity elsewhere in top-10 ({len(wrong_entity_elsewhere)}):**")
        if wrong_entity_elsewhere:
            for item in sorted(wrong_entity_elsewhere, key=lambda x: x["task_id"]):
                lines.append(
                    f"- {item['task_id']} ({item['family']}) — {item['document_id']} "
                    f"({item['document_type']}, {item['line_of_business']}, rank {item['rank']})"
                )
        else:
            lines.append("- _(none)_")
        lines.append("")

    lines.extend(["## Family Breakdown", ""])
    _write_cutup_table(lines, strategies, by_family)

    lines.extend(["## Line of Business Breakdown", ""])
    _write_cutup_table(lines, strategies, by_line_of_business)

    lines.extend(["## Failure Pattern Notes", ""])
    if vector_introduced_forbidden or vector_introduced_noise:
        lines.append(
            "- Vector retrieval occasionally surfaces forbidden or noisy documents "
            "that BM25 does not; review query/document embeddings and filtering."
        )
    if vector_found_required_bm25_missed:
        lines.append(
            "- Vector retrieval recovers required documents missed by BM25; "
            "hybrid fusion may preserve these gains while suppressing noise."
        )
    if not vector_found_required_bm25_missed and not vector_introduced_forbidden:
        lines.append("- No major vector-vs-BM25 failure patterns observed.")
    lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")


def _write_cutup_table(
    lines: list[str],
    strategies: list[str],
    cutup: dict[str, dict[str, dict[str, float]]],
) -> None:
    all_keys: set[str] = set()
    for strategy in strategies:
        all_keys.update(cutup.get(strategy, {}).keys())
    if not all_keys:
        lines.append("_No breakdown data available._")
        lines.append("")
        return

    for key in sorted(all_keys):
        lines.append(f"### {key}")
        lines.append("| metric | " + " | ".join(strategies) + " |")
        lines.append("|" + "---|" * (len(strategies) + 1))
        for field in _METRIC_FIELDS:
            row = f"| {field} |"
            for strategy in strategies:
                value = cutup.get(strategy, {}).get(key, {}).get(field)
                if value is None:
                    row += " - |"
                else:
                    row += f" {value:.4f} |"
            lines.append(row)
        lines.append("")


def _write_task_deltas_csv(path: Path, per_task_deltas: dict[str, Any]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "task_id",
                "family",
                "strategy",
                "baseline_recall_at_10",
                "strategy_recall_at_10",
                "delta",
                "baseline_wrong_version_at_1",
                "strategy_wrong_version_at_1",
                "baseline_stale_in_top_10",
                "strategy_stale_in_top_10",
                "baseline_wrong_entity_at_1",
                "strategy_wrong_entity_at_1",
                "baseline_wrong_entity_in_top_10",
                "strategy_wrong_entity_in_top_10",
            ]
        )
        for strategy, buckets in per_task_deltas.items():
            for entry in (
                buckets.get("improved", [])
                + buckets.get("degraded", [])
                + buckets.get("unchanged", [])
            ):
                writer.writerow(
                    [
                        entry["task_id"],
                        entry["family"],
                        strategy,
                        entry["baseline_recall_at_10"],
                        entry["strategy_recall_at_10"],
                        entry["delta"],
                        entry["baseline_wrong_version_at_1"],
                        entry["strategy_wrong_version_at_1"],
                        entry["baseline_stale_in_top_10"],
                        entry["strategy_stale_in_top_10"],
                        entry["baseline_wrong_entity_at_1"],
                        entry["strategy_wrong_entity_at_1"],
                        entry["baseline_wrong_entity_in_top_10"],
                        entry["strategy_wrong_entity_in_top_10"],
                    ]
                )

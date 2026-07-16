"""Human-readable Markdown report for a retrieval run."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from broker_retrieval_bench.retrieval.models import RunMetrics, TaskResult


def build_report(run_metrics: RunMetrics, task_results: list[TaskResult], config: dict) -> str:
    lines: list[str] = []
    lines.append("# Retrieval Run Report")
    lines.append("")
    lines.append("## Dataset Summary")
    lines.append("")
    lines.append(f"- Strategy: `{config.get('strategy')}`")
    lines.append(f"- Top-k: {config.get('top_k')}")
    lines.append(f"- Timestamp: {config.get('timestamp')}")
    lines.append(f"- Tasks evaluated: {run_metrics.num_tasks}")
    lines.append("")

    lines.append("## Aggregate Metrics")
    lines.append("")
    lines.append(f"- Recall@5: {run_metrics.recall_at_5:.3f}")
    lines.append(f"- Recall@10: {run_metrics.recall_at_10:.3f}")
    lines.append(f"- MRR@10: {run_metrics.mrr_at_10:.3f}")
    lines.append(f"- nDCG@10: {run_metrics.ndcg_at_10:.3f}")
    lines.append(f"- Forbidden@10 rate: {run_metrics.forbidden_at_10_rate:.3f}")
    lines.append(f"- Wrong-version@10 rate: {run_metrics.wrong_version_at_10_rate:.3f}")
    lines.append(f"- Wrong-version@1 rate: {run_metrics.wrong_version_at_1_rate:.3f}")
    lines.append(f"- Wrong-version@3 rate: {run_metrics.wrong_version_at_3_rate:.3f}")
    lines.append(f"- Wrong-version@5 rate: {run_metrics.wrong_version_at_5_rate:.3f}")
    lines.append(f"- Average stale documents in top-10: {run_metrics.average_stale_documents_in_top_10:.3f}")
    lines.append(f"- Noise@10 rate: {run_metrics.noise_at_10_rate:.3f}")
    lines.append(f"- Wrong-entity@10 rate: {run_metrics.wrong_entity_at_10_rate:.3f}")
    lines.append(f"- Wrong-entity@1 rate: {run_metrics.wrong_entity_at_1_rate:.3f}")
    lines.append(f"- Wrong-entity@3 rate: {run_metrics.wrong_entity_at_3_rate:.3f}")
    lines.append(f"- Wrong-entity@5 rate: {run_metrics.wrong_entity_at_5_rate:.3f}")
    lines.append(f"- Average wrong-entity documents in top-10: {run_metrics.average_wrong_entity_documents_in_top_10:.3f}")
    lines.append("")

    lines.append("## Metrics by Task Family")
    lines.append("")
    if run_metrics.by_family:
        for family, vals in run_metrics.by_family.items():
            lines.append(f"### {family}")
            for key, value in vals.items():
                lines.append(f"- {key}: {value:.3f}")
            lines.append("")
    else:
        lines.append("_No family breakdown available._")
        lines.append("")

    lines.append("## Metrics by Line of Business")
    lines.append("")
    if run_metrics.by_line_of_business:
        for lob, vals in run_metrics.by_line_of_business.items():
            lines.append(f"### {lob}")
            for key, value in vals.items():
                lines.append(f"- {key}: {value:.3f}")
            lines.append("")
    else:
        lines.append("_No line-of-business breakdown available._")
        lines.append("")

    lines.append("## Worst Tasks (by Recall@10)")
    lines.append("")
    worst = sorted(task_results, key=lambda r: r.metrics.recall_at_10)[:10]
    if worst:
        lines.append("| task_id | recall@10 | mrr@10 | nDCG@10 |")
        lines.append("|---|---|---|---|")
        for result in worst:
            m = result.metrics
            lines.append(f"| {result.task_id} | {m.recall_at_10:.3f} | {m.mrr_at_10:.3f} | {m.ndcg_at_10:.3f} |")
    else:
        lines.append("_No tasks evaluated._")
    lines.append("")

    lines.append("## Tasks with Forbidden Documents in Top 10")
    lines.append("")
    forbidden = [r for r in task_results if r.metrics.has_forbidden_at_10]
    if forbidden:
        for result in forbidden:
            bad = [d.document_id for d in result.retrieved_documents[:10] if d.label == "forbidden"]
            lines.append(f"- `{result.task_id}`: {bad}")
    else:
        lines.append("_No forbidden documents retrieved._")
    lines.append("")

    lines.append("## Notes on Common Failure Patterns")
    lines.append("")
    stale_count = sum(1 for r in task_results if r.metrics.has_wrong_version_at_10)
    stale_first = sum(1 for r in task_results if r.metrics.has_wrong_version_at_1)
    stale_lower = sum(
        1
        for r in task_results
        if r.metrics.has_wrong_version_at_10 and not r.metrics.has_wrong_version_at_1
    )
    we_count = sum(1 for r in task_results if r.metrics.has_wrong_entity_at_10)
    we_first = sum(1 for r in task_results if r.metrics.has_wrong_entity_at_1)
    we_lower = sum(
        1
        for r in task_results
        if r.metrics.has_wrong_entity_at_10 and not r.metrics.has_wrong_entity_at_1
    )
    noisy_count = sum(1 for r in task_results if r.metrics.noise_at_10 > 0)
    lines.append(f"- Tasks returning a wrong/stale version: {stale_count}")
    lines.append(f"- Tasks returning a stale doc at rank 1: {stale_first}")
    lines.append(f"- Tasks returning a stale doc lower in top-10: {stale_lower}")
    lines.append(f"- Tasks returning a wrong-entity doc: {we_count}")
    lines.append(f"- Tasks returning a wrong-entity doc at rank 1: {we_first}")
    lines.append(f"- Tasks returning a wrong-entity doc lower in top-10: {we_lower}")
    lines.append(f"- Tasks with any distractor/forbidden noise in top-10: {noisy_count}")
    lines.append("")

    return "\n".join(lines)


def write_report(run_dir: Path) -> Path:
    """Read a run directory and write ``report.md`` from its artifacts."""
    run_dir = Path(run_dir)
    config_path = run_dir / "config.yaml"
    metrics_path = run_dir / "metrics.json"
    results_path = run_dir / "results.jsonl"

    config: dict[str, Any] = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    run_metrics = RunMetrics.model_validate_json(metrics_path.read_text(encoding="utf-8"))
    task_results: list[TaskResult] = [
        TaskResult.model_validate_json(line)
        for line in results_path.read_text(encoding="utf-8").strip().splitlines()
        if line.strip()
    ]

    report = build_report(run_metrics, task_results, config)
    report_path = run_dir / "report.md"
    report_path.write_text(report, encoding="utf-8")
    return report_path

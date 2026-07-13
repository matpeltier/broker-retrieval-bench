"""Run retrieval evaluation and write run artifacts."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import yaml

from broker_retrieval_bench import paths
from broker_retrieval_bench.gold.models import RetrievalTask, load_tasks
from broker_retrieval_bench.indexing.manifest_loader import ManifestData, load_manifest
from broker_retrieval_bench.retrieval.base import get_retriever
from broker_retrieval_bench.retrieval.filters import build_filters
from broker_retrieval_bench.retrieval.metrics import aggregate, compute_task_metrics
from broker_retrieval_bench.retrieval.models import RetrievedDocument, RunMetrics, TaskResult


def _label_for(doc: RetrievedDocument, task: RetrievalTask) -> str | None:
    if doc.document_id in task.required_documents:
        return "required"
    if doc.document_id in task.supporting_documents:
        return "supporting"
    if doc.document_id in task.distractor_documents:
        return "distractor"
    if doc.document_id in task.forbidden_documents:
        return "forbidden"
    return None


def _label_retrieved(
    retrieved: list[RetrievedDocument], task: RetrievalTask
) -> list[RetrievedDocument]:
    return [doc.model_copy(update={"label": _label_for(doc, task)}) for doc in retrieved]


def run_eval(
    manifest_path: Path,
    gold_path: Path,
    workspace_root: Path,
    *,
    strategy: str = "bm25",
    top_k: int = 10,
    run_dir: Path | None = None,
) -> Path:
    """Run a retrieval evaluation over a gold dataset and persist run artifacts.

    Args:
        manifest_path: Path to the workspace manifest YAML.
        gold_path: Path to the gold retrieval tasks YAML.
        workspace_root: Root directory containing ``synthetic_workspace/``,
            ``manifests/``, ``gold/``, and the SQLite index.
        strategy: Retrieval strategy name (must be registered in
            ``retrieval.base.STRATEGIES``).
        top_k: Number of documents to retrieve per task.
        run_dir: Explicit output directory. If ``None``, a new directory is
            created under ``workspace_root/runs/retrieval`` using the current
            UTC timestamp.

    Returns:
        The path to the run directory.
    """
    manifest = load_manifest(manifest_path, workspace_root)
    tasks = load_tasks(gold_path)

    index_path = workspace_root / paths.SQLITE_INDEX_PATH
    retriever = get_retriever(strategy, index_path, manifest)

    timestamp = datetime.now(timezone.utc).isoformat()
    if run_dir is None:
        run_dir = workspace_root / paths.RETRIEVAL_RUNS_DIR / timestamp.replace(":", "-")
    run_dir.mkdir(parents=True, exist_ok=True)

    config = {
        "strategy": strategy,
        "top_k": top_k,
        "timestamp": timestamp,
        "index_path": str(index_path),
        "manifest_path": str(manifest_path),
        "gold_path": str(gold_path),
    }
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))

    task_results: list[TaskResult] = []
    results_path = run_dir / "results.jsonl"
    with results_path.open("w") as fh:
        for task in tasks:
            filters = build_filters(task)
            retrieved = retriever.retrieve(task.user_query, filters, top_k)
            labeled = _label_retrieved(retrieved, task)
            metrics = compute_task_metrics(task, labeled, top_k)
            result = TaskResult(
                task_id=task.task_id,
                task_family=task.task_family,
                line_of_business=task.line_of_business,
                query=task.user_query,
                top_k=top_k,
                retrieved_documents=labeled,
                metrics=metrics,
            )
            task_results.append(result)
            fh.write(result.model_dump_json() + "\n")

    run_metrics = aggregate(task_results)
    (run_dir / "metrics.json").write_text(run_metrics.model_dump_json(indent=2))

    return run_dir

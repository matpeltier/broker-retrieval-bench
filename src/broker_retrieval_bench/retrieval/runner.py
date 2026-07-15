"""Run retrieval evaluation and write run artifacts."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import yaml

from broker_retrieval_bench import paths
from broker_retrieval_bench.gold.models import RetrievalTask, load_tasks
from broker_retrieval_bench.indexing.manifest_loader import ManifestData, load_manifest
from broker_retrieval_bench.retrieval.base import STRATEGIES, get_retriever
from broker_retrieval_bench.retrieval.embedding_config import EmbeddingConfig
from broker_retrieval_bench.retrieval.filters import build_filters
from broker_retrieval_bench.retrieval.hybrid_retriever import HybridRetriever
from broker_retrieval_bench.retrieval.metrics import aggregate, compute_task_metrics
from broker_retrieval_bench.retrieval.models import RetrievedDocument, RunMetrics, TaskResult
from broker_retrieval_bench.retrieval.vector_retriever import VectorRetriever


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
    embedding_config: EmbeddingConfig | None = None,
    embedding_client=None,
) -> Path:
    """Run a retrieval evaluation over a gold dataset and persist run artifacts.

    Args:
        manifest_path: Path to the workspace manifest YAML.
        gold_path: Path to the gold retrieval tasks YAML.
        workspace_root: Root directory containing ``synthetic_workspace/``,
            ``manifests/``, ``gold/``, and the SQLite index.
        strategy: Retrieval strategy name. ``bm25`` uses the SQLite FTS5 index;
            ``vector`` uses the FAISS index; ``hybrid`` fuses BM25 and vector
            rankings with RRF.
        top_k: Number of documents to retrieve per task.
        run_dir: Explicit output directory. If ``None``, a new directory is
            created under ``workspace_root/runs/retrieval`` using the current
            UTC timestamp.
        embedding_config: Configuration for embedding-backed strategies. If
            ``None`` and required by the strategy, it is loaded from environment
            variables.
        embedding_client: Optional embedding client to inject into vector or
            hybrid retrievers for testing. If ``None``, the retriever builds its
            own client from ``embedding_config`` or environment variables.

    Returns:
        The path to the run directory.
    """
    manifest = load_manifest(manifest_path, workspace_root)
    tasks = load_tasks(gold_path)

    # Strategy-aware index path resolution. The bm25 branch is intentionally
    # kept identical to the original implementation so existing tests and the
    # default CLI path remain byte-for-byte unchanged. Vector and hybrid are
    # constructed directly with their extra kwargs rather than through the
    # generic 2-arg factory to keep that factory simple.
    if strategy == "bm25":
        index_path = workspace_root / paths.SQLITE_INDEX_PATH
        retriever = get_retriever(strategy, index_path, manifest)
    elif strategy == "vector":
        index_path = workspace_root / paths.FAISS_INDEX_DIR
        if not index_path.exists():
            raise FileNotFoundError(f"FAISS index missing for vector: {index_path}")
        if embedding_config is None:
            embedding_config = EmbeddingConfig.from_env()
        retriever = VectorRetriever(
            index_path, manifest, embedding_client=embedding_client
        )
    elif strategy == "hybrid":
        index_path = workspace_root / paths.INDEXES_DIR
        if not index_path.exists():
            raise FileNotFoundError(f"Index directory missing for hybrid: {index_path}")
        if embedding_config is None:
            embedding_config = EmbeddingConfig.from_env()
        retriever = HybridRetriever(
            index_path,
            manifest,
            embedding_client=embedding_client,
            config=embedding_config,
        )
    else:
        raise ValueError(
            f"Unknown retrieval strategy: {strategy!r}. "
            f"Available: {list(STRATEGIES.keys())}"
        )

    timestamp = datetime.now(timezone.utc).isoformat()
    if run_dir is None:
        run_dir = workspace_root / paths.RETRIEVAL_RUNS_DIR / timestamp.replace(":", "-")
    run_dir.mkdir(parents=True, exist_ok=True)

    config: dict[str, object] = {
        "strategy": strategy,
        "top_k": top_k,
        "timestamp": timestamp,
        "index_path": str(index_path),
        "manifest_path": str(manifest_path),
        "gold_path": str(gold_path),
    }
    if strategy in ("vector", "hybrid"):
        faiss_metadata_path = workspace_root / paths.FAISS_INDEX_DIR / "metadata.json"
        faiss_metadata = json.loads(faiss_metadata_path.read_text())
        config.update(
            {
                "embedding_model": embedding_config.embedding_model,
                "dimensions": faiss_metadata["dimensions"],
                "similarity_metric": faiss_metadata["similarity_metric"],
                "embedding_batch_size": embedding_config.embedding_batch_size,
                "embedding_concurrency": embedding_config.embedding_concurrency,
            }
        )
        if strategy == "hybrid":
            config.update(
                {
                    "hybrid_rrf_k": embedding_config.hybrid_rrf_k,
                    "hybrid_bm25_candidates": embedding_config.hybrid_bm25_candidates,
                    "hybrid_vector_candidates": embedding_config.hybrid_vector_candidates,
                }
            )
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

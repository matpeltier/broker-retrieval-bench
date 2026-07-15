"""Command-line interface."""
from __future__ import annotations

import asyncio
import sys
from datetime import datetime, timezone
from pathlib import Path

import click
from dotenv import load_dotenv

# Auto-load .env from cwd so users don't need to manually source it.
# Explicit env vars (already exported) take precedence over .env values.
load_dotenv(".env")

from broker_retrieval_bench import paths
from broker_retrieval_bench.config import Config, ConfigError
from broker_retrieval_bench.generation.content import ContentGenerationError
from broker_retrieval_bench.generation.pipeline import SeedError, run_seed
from broker_retrieval_bench.gold.models import load_tasks
from broker_retrieval_bench.indexing.manifest_loader import load_manifest
from broker_retrieval_bench.indexing.sqlite_index import build_index
from broker_retrieval_bench.indexing.vector_index import build_vector_index
from broker_retrieval_bench.retrieval.base import get_retriever
from broker_retrieval_bench.retrieval.comparison import ComparisonError, compare_runs
from broker_retrieval_bench.retrieval.embedding_client import EmbeddingClient
from broker_retrieval_bench.retrieval.embedding_config import EmbeddingConfig, EmbeddingConfigError
from broker_retrieval_bench.retrieval.filters import build_filters
from broker_retrieval_bench.retrieval.report import write_report
from broker_retrieval_bench.retrieval.runner import run_eval
from broker_retrieval_bench.workflow.config import WorkflowConfig, WorkflowConfigError
from broker_retrieval_bench.workflow.context import build_context_packages, ContextBuildError
from broker_retrieval_bench.workflow.generator import run_workflow
from broker_retrieval_bench.workflow.judge import judge_workflow
from broker_retrieval_bench.workflow.openrouter import WorkflowClient, WorkflowGenerationError
from broker_retrieval_bench.workflow.report import generate_report, ReportError
from broker_retrieval_bench.workflow.retrieval_run import load_retrieval_run, RetrievalRunError
from broker_retrieval_bench.workflow.review import update_review_csv, ReviewError
from broker_retrieval_bench.workflow.runs import (
    WORKFLOW_RUNS_DIR,
    WorkflowRunError,
    create_workflow_run_dir,
    iter_context_packages,
    write_run_config,
)


@click.group()
def cli() -> None:
    """broker-retrieval-bench: synthetic brokerage workspace generator."""


def _timestamp() -> str:
    """Return an ISO-8601 UTC timestamp for run directories."""
    return datetime.now(timezone.utc).isoformat()


@cli.command()
@click.option("--force", is_flag=True, help="Regenerate even if a workspace already exists.")
def seed(force: bool) -> None:
    """Generate the canonical synthetic workspace."""
    try:
        config = Config.from_env()
    except ConfigError as exc:
        click.echo(f"Configuration error: {exc}", err=True)
        sys.exit(2)
    try:
        run_seed(config, force=force)
    except SeedError as exc:
        click.echo(f"Seed refused: {exc}", err=True)
        sys.exit(1)
    except ContentGenerationError as exc:
        click.echo(f"Generation failed: {exc}", err=True)
        sys.exit(1)
    click.echo(
        "Workspace generated at synthetic_workspace/, manifests/workspace_manifest.yaml, "
        "and gold/retrieval_tasks.yaml."
    )


@cli.command()
@click.option("--force", is_flag=True, help="Delete and rebuild the index.")
@click.option(
    "--strategy",
    default="bm25",
    show_default=True,
    type=click.Choice(["bm25", "vector", "hybrid"]),
    help="Index type to build.",
)
def index(force: bool, strategy: str) -> None:
    """Build the search index from the canonical workspace."""
    workspace_root = Path.cwd()
    manifest_path = workspace_root / paths.MANIFEST_PATH
    workspace_dir = workspace_root / paths.WORKSPACE_DIR

    if not manifest_path.exists():
        raise click.ClickException(f"Manifest not found: {manifest_path}")
    if not workspace_dir.exists():
        raise click.ClickException(f"Workspace not found: {workspace_dir}")

    manifest = load_manifest(manifest_path, workspace_root)

    if strategy == "bm25":
        dest = workspace_root / paths.SQLITE_INDEX_PATH
        try:
            build_index(manifest, dest, workspace_root, force=force)
        except FileExistsError as exc:
            raise click.ClickException(str(exc)) from exc
        click.echo(f"Indexed {len(manifest.documents)} documents to {dest}")
    elif strategy == "vector":
        try:
            config = EmbeddingConfig.from_env()
        except EmbeddingConfigError as exc:
            raise click.ClickException(str(exc)) from exc
        client = EmbeddingClient(config)
        dest_dir = workspace_root / paths.FAISS_INDEX_DIR
        try:
            build_vector_index(
                manifest,
                dest_dir,
                workspace_root,
                embedding_client=client,
                embedding_model=config.embedding_model,
                force=force,
            )
        except FileExistsError as exc:
            raise click.ClickException(str(exc)) from exc
        click.echo(f"Indexed {len(manifest.documents)} documents to {dest_dir}")
    elif strategy == "hybrid":
        sqlite_dest = workspace_root / paths.SQLITE_INDEX_PATH
        faiss_dest = workspace_root / paths.FAISS_INDEX_DIR
        try:
            config = EmbeddingConfig.from_env()
        except EmbeddingConfigError as exc:
            raise click.ClickException(str(exc)) from exc
        client = EmbeddingClient(config)

        built_any = False
        if force:
            try:
                build_index(manifest, sqlite_dest, workspace_root, force=True)
                build_vector_index(
                    manifest,
                    faiss_dest,
                    workspace_root,
                    embedding_client=client,
                    embedding_model=config.embedding_model,
                    force=True,
                )
            except FileExistsError as exc:
                raise click.ClickException(str(exc)) from exc
            built_any = True
        else:
            if not sqlite_dest.exists():
                try:
                    build_index(manifest, sqlite_dest, workspace_root, force=False)
                except FileExistsError as exc:
                    raise click.ClickException(str(exc)) from exc
                built_any = True
            if not faiss_dest.exists():
                try:
                    build_vector_index(
                        manifest,
                        faiss_dest,
                        workspace_root,
                        embedding_client=client,
                        embedding_model=config.embedding_model,
                        force=False,
                    )
                except FileExistsError as exc:
                    raise click.ClickException(str(exc)) from exc
                built_any = True
        if built_any:
            click.echo(
                f"Indexed {len(manifest.documents)} documents to {workspace_root / paths.INDEXES_DIR}"
            )
        else:
            click.echo(
                f"Skipped existing indexes in {workspace_root / paths.INDEXES_DIR} (use --force to rebuild)"
            )


@cli.command()
@click.option("--task-id", required=True, help="Task ID from gold/retrieval_tasks.yaml.")
@click.option("--top-k", default=10, show_default=True, help="Number of results to show.")
@click.option(
    "--strategy",
    default="bm25",
    show_default=True,
    type=click.Choice(["bm25", "vector", "hybrid"]),
    help="Retrieval strategy to use.",
)
def retrieve(task_id: str, top_k: int, strategy: str) -> None:
    """Run retrieval for a single task and print ranked results."""
    workspace_root = Path.cwd()
    manifest_path = workspace_root / paths.MANIFEST_PATH
    gold_path = workspace_root / paths.GOLD_TASKS_PATH

    if strategy == "bm25":
        index_path = workspace_root / paths.SQLITE_INDEX_PATH
    elif strategy == "vector":
        index_path = workspace_root / paths.FAISS_INDEX_DIR
    elif strategy == "hybrid":
        index_path = workspace_root / paths.INDEXES_DIR

    if not manifest_path.exists():
        raise click.ClickException(f"Manifest not found: {manifest_path}")
    if not gold_path.exists():
        raise click.ClickException(f"Gold tasks not found: {gold_path}")
    if not index_path.exists():
        raise click.ClickException(f"Index not found: {index_path}. Run 'index --strategy {strategy}' first.")

    manifest = load_manifest(manifest_path, workspace_root)
    tasks = {t.task_id: t for t in load_tasks(gold_path)}
    if task_id not in tasks:
        raise click.ClickException(f"Task not found: {task_id}")
    task = tasks[task_id]

    if strategy == "bm25":
        retriever = get_retriever(strategy, index_path, manifest)
    else:
        try:
            config = EmbeddingConfig.from_env()
        except EmbeddingConfigError as exc:
            raise click.ClickException(str(exc)) from exc
        retriever = get_retriever(
            strategy, index_path, manifest, embedding_client=EmbeddingClient(config)
        )
    filters = build_filters(task)
    results = retriever.retrieve(task.user_query, filters, top_k)

    label_map = (
        set(task.required_documents),
        set(task.supporting_documents),
        set(task.distractor_documents),
        set(task.forbidden_documents),
    )
    names = ["required", "supporting", "distractor", "forbidden"]
    click.echo(f"Task: {task.task_id} | Query: {task.user_query}")

    if strategy == "bm25":
        click.echo(
            f"{'rank':<6}{'score':<10}{'label':<12}{'document_id':<40}{'source_system':<16}{'document_type':<16}{'path'}"
        )
        for doc in results:
            label = next((names[i] for i, ids in enumerate(label_map) if doc.document_id in ids), None)
            click.echo(
                f"{doc.rank:<6}{doc.score:<10.3f}{str(label):<12}{doc.document_id:<40}"
                f"{doc.source_system:<16}{doc.document_type:<16}{doc.path}"
            )
    elif strategy == "vector":
        click.echo(
            f"{'rank':<6}{'score':<10}{'vector_score':<12}{'label':<12}"
            f"{'document_id':<40}{'source_system':<16}{'document_type':<16}{'path'}"
        )
        for doc in results:
            label = next((names[i] for i, ids in enumerate(label_map) if doc.document_id in ids), None)
            vector_score = f"{doc.vector_score:.3f}" if doc.vector_score is not None else ""
            click.echo(
                f"{doc.rank:<6}{doc.score:<10.3f}{vector_score:<12}{str(label):<12}"
                f"{doc.document_id:<40}{doc.source_system:<16}{doc.document_type:<16}{doc.path}"
            )
    elif strategy == "hybrid":
        click.echo(
            f"{'rank':<6}{'score':<10}{'bm25_rank':<10}{'vector_rank':<10}{'hybrid_score':<12}"
            f"{'label':<12}{'document_id':<40}{'source_system':<16}{'document_type':<16}{'path'}"
        )
        for doc in results:
            label = next((names[i] for i, ids in enumerate(label_map) if doc.document_id in ids), None)
            bm25_rank = str(doc.bm25_rank) if doc.bm25_rank is not None else ""
            vector_rank = str(doc.vector_rank) if doc.vector_rank is not None else ""
            hybrid_score = f"{doc.hybrid_score:.3f}" if doc.hybrid_score is not None else ""
            click.echo(
                f"{doc.rank:<6}{doc.score:<10.3f}{bm25_rank:<10}{vector_rank:<10}{hybrid_score:<12}"
                f"{str(label):<12}{doc.document_id:<40}{doc.source_system:<16}{doc.document_type:<16}{doc.path}"
            )


@cli.command(name="eval-retrieval")
@click.option("--top-k", default=10, show_default=True, help="Top-k cutoff for evaluation.")
@click.option(
    "--strategy",
    default="bm25",
    show_default=True,
    type=click.Choice(["bm25", "vector", "hybrid"]),
    help="Retrieval strategy to evaluate.",
)
def eval_retrieval(top_k: int, strategy: str) -> None:
    """Evaluate retrieval for all tasks and write a timestamped run directory."""
    workspace_root = Path.cwd()
    manifest_path = workspace_root / paths.MANIFEST_PATH
    gold_path = workspace_root / paths.GOLD_TASKS_PATH

    if not manifest_path.exists():
        raise click.ClickException(f"Manifest not found: {manifest_path}")
    if not gold_path.exists():
        raise click.ClickException(f"Gold tasks not found: {gold_path}")

    run_kwargs: dict[str, object] = {"strategy": strategy, "top_k": top_k}
    if strategy in ("vector", "hybrid"):
        try:
            config = EmbeddingConfig.from_env()
        except EmbeddingConfigError as exc:
            raise click.ClickException(str(exc)) from exc
        client = EmbeddingClient(config)
        run_kwargs["embedding_config"] = config
        run_kwargs["embedding_client"] = client

    run_dir = run_eval(
        manifest_path=manifest_path,
        gold_path=gold_path,
        workspace_root=workspace_root,
        **run_kwargs,
    )
    report_path = write_report(run_dir)
    click.echo(f"Wrote run artifacts to {run_dir}")
    click.echo(f"Wrote report to {report_path}")


@cli.command(name="compare-retrieval")
@click.option(
    "--runs",
    "runs",
    required=True,
    multiple=True,
    type=click.Path(exists=True),
    help="Two or more retrieval run directories to compare.",
)
def compare_retrieval(runs: tuple[str, ...]) -> None:
    """Compare multiple retrieval runs and write a timestamped comparison report."""
    if len(runs) < 2:
        raise click.ClickException(
            "compare-retrieval requires at least two run directories."
        )
    workspace_root = Path.cwd()
    timestamp = _timestamp()
    dest = workspace_root / paths.RETRIEVAL_COMPARISONS_DIR / timestamp.replace(":", "-")
    try:
        dest_dir = compare_runs([Path(r) for r in runs], dest)
    except ComparisonError as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"Comparison written to {dest_dir}")


@cli.command("run-workflow")
@click.option("--retrieval-run", "retrieval_run", required=True, type=Path,
              help="Path to a retrieval run directory or results.jsonl file.")
@click.option("--top-k", "top_k", type=int, default=None,
              help="Override the configured top_k value.")
@click.option("--workspace-dir", "workspace_dir", type=Path, default=".",
              help="Root directory for resolving relative document paths.")
@click.option("--manifest", "manifest_path", type=click.Path(),
              default="manifests/workspace_manifest.yaml", show_default=True,
              help="Workspace manifest YAML used to validate referenced document IDs.")
def run_workflow_cmd(
    retrieval_run: Path,
    top_k: int | None,
    workspace_dir: Path,
    manifest_path: str,
) -> None:
    """Build context packages from a retrieval run and generate workflow outputs."""
    try:
        config = WorkflowConfig.from_env()
    except WorkflowConfigError as exc:
        click.echo(f"Configuration error: {exc}", err=True)
        sys.exit(2)

    effective_top_k = top_k if top_k is not None else config.top_k

    try:
        records = load_retrieval_run(retrieval_run)
    except RetrievalRunError as exc:
        click.echo(f"Failed to load retrieval run: {exc}", err=True)
        sys.exit(1)

    try:
        packages = build_context_packages(
            records,
            workspace_dir=workspace_dir,
            max_context_chars=config.max_context_chars,
            top_k=effective_top_k,
            max_tasks=config.max_tasks,
            manifest_path=manifest_path,
        )
    except ContextBuildError as exc:
        click.echo(f"Failed to build context packages: {exc}", err=True)
        sys.exit(1)

    try:
        run_dir = create_workflow_run_dir()
    except WorkflowRunError as exc:
        click.echo(f"Failed to create workflow run directory: {exc}", err=True)
        sys.exit(1)

    write_run_config(
        run_dir,
        config,
        retrieval_run_path=str(retrieval_run),
        workspace_dir=str(workspace_dir),
        top_k=effective_top_k,
    )

    client = WorkflowClient(config)
    try:
        task_ids = asyncio.run(
            run_workflow(packages, client=client, run_dir=run_dir, eval_model=config.eval_model)
        )
    except WorkflowGenerationError as exc:
        click.echo(f"Workflow generation failed: {exc}", err=True)
        sys.exit(1)

    click.echo(f"Workflow run written to {run_dir} ({len(task_ids)} task(s)).")


@cli.command("judge-workflow")
@click.option("--workflow-run", "workflow_run", required=True, type=Path,
              help="Path to an existing workflow run directory.")
def judge_workflow_cmd(workflow_run: Path) -> None:
    """Generate judge suggestions for a workflow run."""
    try:
        config = WorkflowConfig.from_env()
    except WorkflowConfigError as exc:
        click.echo(f"Configuration error: {exc}", err=True)
        sys.exit(2)

    try:
        packages = list(iter_context_packages(workflow_run))
    except WorkflowRunError as exc:
        click.echo(f"Failed to load workflow run: {exc}", err=True)
        sys.exit(1)

    client = WorkflowClient(config)
    try:
        task_ids = asyncio.run(
            judge_workflow(packages, client=client, run_dir=workflow_run, judge_model=config.judge_model)
        )
    except WorkflowGenerationError as exc:
        click.echo(f"Judge workflow failed: {exc}", err=True)
        sys.exit(1)

    click.echo(f"Judge suggestions written to {workflow_run} ({len(task_ids)} task(s)).")


@cli.command("review-workflow")
@click.option("--workflow-run", "workflow_run", required=True, type=Path,
              help="Path to an existing workflow run directory.")
def review_workflow_cmd(workflow_run: Path) -> None:
    """Create or update a human-reviewable scores file for a workflow run."""
    try:
        path = update_review_csv(workflow_run)
    except ReviewError as exc:
        click.echo(f"Review update failed: {exc}", err=True)
        sys.exit(1)

    click.echo(f"Review file at {path}.")


@cli.command("report-workflow")
@click.option("--workflow-run", "workflow_run", required=True, type=Path,
              help="Path to an existing workflow run directory.")
def report_workflow_cmd(workflow_run: Path) -> None:
    """Aggregate reviewed scores into metrics and reports for a workflow run."""
    try:
        metrics = generate_report(workflow_run)
    except ReportError as exc:
        click.echo(f"Report generation failed: {exc}", err=True)
        sys.exit(1)

    average = metrics["average_total_score"]
    count = metrics["count_reviewed_tasks"]
    click.echo(
        f"Report for {workflow_run}: {count} reviewed task(s), "
        f"average total score {average:.2f}/35. See report.md."
    )


if __name__ == "__main__":
    cli()

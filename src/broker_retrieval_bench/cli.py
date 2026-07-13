"""Command-line interface."""
from __future__ import annotations

import sys
from pathlib import Path

import click

from broker_retrieval_bench import paths
from broker_retrieval_bench.config import Config, ConfigError
from broker_retrieval_bench.generation.content import ContentGenerationError
from broker_retrieval_bench.generation.pipeline import SeedError, run_seed
from broker_retrieval_bench.gold.models import load_tasks
from broker_retrieval_bench.indexing.manifest_loader import load_manifest
from broker_retrieval_bench.indexing.sqlite_index import build_index
from broker_retrieval_bench.retrieval.base import get_retriever
from broker_retrieval_bench.retrieval.filters import build_filters
from broker_retrieval_bench.retrieval.report import write_report
from broker_retrieval_bench.retrieval.runner import run_eval


@click.group()
def cli() -> None:
    """broker-retrieval-bench: synthetic brokerage workspace generator."""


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
def index(force: bool) -> None:
    """Build the SQLite FTS5 index from the canonical workspace."""
    workspace_root = Path.cwd()
    manifest_path = workspace_root / paths.MANIFEST_PATH
    dest = workspace_root / paths.SQLITE_INDEX_PATH
    workspace_dir = workspace_root / paths.WORKSPACE_DIR

    if not manifest_path.exists():
        raise click.ClickException(f"Manifest not found: {manifest_path}")
    if not workspace_dir.exists():
        raise click.ClickException(f"Workspace not found: {workspace_dir}")

    manifest = load_manifest(manifest_path, workspace_root)
    try:
        build_index(manifest, dest, workspace_root, force=force)
    except FileExistsError as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"Indexed {len(manifest.documents)} documents to {dest}")


@cli.command()
@click.option("--task-id", required=True, help="Task ID from gold/retrieval_tasks.yaml.")
@click.option("--top-k", default=10, show_default=True, help="Number of results to show.")
def retrieve(task_id: str, top_k: int) -> None:
    """Run retrieval for a single task and print ranked results."""
    workspace_root = Path.cwd()
    manifest_path = workspace_root / paths.MANIFEST_PATH
    gold_path = workspace_root / paths.GOLD_TASKS_PATH
    index_path = workspace_root / paths.SQLITE_INDEX_PATH

    if not manifest_path.exists():
        raise click.ClickException(f"Manifest not found: {manifest_path}")
    if not gold_path.exists():
        raise click.ClickException(f"Gold tasks not found: {gold_path}")
    if not index_path.exists():
        raise click.ClickException(f"Index not found: {index_path}. Run 'index' first.")

    manifest = load_manifest(manifest_path, workspace_root)
    tasks = {t.task_id: t for t in load_tasks(gold_path)}
    if task_id not in tasks:
        raise click.ClickException(f"Task not found: {task_id}")
    task = tasks[task_id]

    retriever = get_retriever("bm25", index_path, manifest)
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
    click.echo(
        f"{'rank':<6}{'score':<10}{'label':<12}{'document_id':<40}{'source_system':<16}{'document_type':<16}{'path'}"
    )
    for doc in results:
        label = next((names[i] for i, ids in enumerate(label_map) if doc.document_id in ids), None)
        click.echo(
            f"{doc.rank:<6}{doc.score:<10.3f}{str(label):<12}{doc.document_id:<40}"
            f"{doc.source_system:<16}{doc.document_type:<16}{doc.path}"
        )


@cli.command(name="eval-retrieval")
@click.option("--top-k", default=10, show_default=True, help="Top-k cutoff for evaluation.")
def eval_retrieval(top_k: int) -> None:
    """Evaluate retrieval for all tasks and write a timestamped run directory."""
    workspace_root = Path.cwd()
    manifest_path = workspace_root / paths.MANIFEST_PATH
    gold_path = workspace_root / paths.GOLD_TASKS_PATH

    if not manifest_path.exists():
        raise click.ClickException(f"Manifest not found: {manifest_path}")
    if not gold_path.exists():
        raise click.ClickException(f"Gold tasks not found: {gold_path}")

    run_dir = run_eval(
        manifest_path=manifest_path,
        gold_path=gold_path,
        workspace_root=workspace_root,
        strategy="bm25",
        top_k=top_k,
    )
    report_path = write_report(run_dir)
    click.echo(f"Wrote run artifacts to {run_dir}")
    click.echo(f"Wrote report to {report_path}")

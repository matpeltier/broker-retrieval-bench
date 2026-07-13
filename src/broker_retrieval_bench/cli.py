"""Command-line interface."""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import click

from broker_retrieval_bench.config import Config, ConfigError
from broker_retrieval_bench.generation.content import ContentGenerationError
from broker_retrieval_bench.generation.pipeline import SeedError, run_seed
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

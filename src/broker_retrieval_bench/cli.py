"""Command-line interface."""
from __future__ import annotations

import sys

import click

from broker_retrieval_bench.config import Config, ConfigError
from broker_retrieval_bench.generation.content import ContentGenerationError
from broker_retrieval_bench.generation.pipeline import SeedError, run_seed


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

"""End-to-end seed pipeline orchestration."""
from __future__ import annotations

import asyncio
import shutil
import time
from pathlib import Path

from broker_retrieval_bench.config import Config
from broker_retrieval_bench.generation.content import ContentGenerator
from broker_retrieval_bench.generation.entities import EntityFactory
from broker_retrieval_bench.generation.noise import NoisePlanner
from broker_retrieval_bench.gold import GoldGenerationError, GoldTaskGenerator
from broker_retrieval_bench.gold.writer import GoldWriteError, write_gold
from broker_retrieval_bench.manifests.manifest import ManifestBuilder
from broker_retrieval_bench.models import Workspace
from broker_retrieval_bench.paths import GOLD_DIR, MANIFESTS_DIR, STAGING_DIR, WORKSPACE_DIR
from broker_retrieval_bench.workspace.writer import WorkspaceWriter


class SeedError(Exception):
    pass


def run_seed(config: Config, force: bool = False, workspace_root: Path | None = None) -> Path:
    root = workspace_root or Path.cwd()
    ws_path = root / WORKSPACE_DIR
    manifest_path = root / MANIFESTS_DIR / "workspace_manifest.yaml"
    gold_tasks_path = root / GOLD_DIR / "retrieval_tasks.yaml"
    if (ws_path.exists() or manifest_path.exists() or gold_tasks_path.exists()) and not force:
        raise SeedError(
            "Workspace already exists. Use `broker-retrieval-bench seed --force` to regenerate.")

    started = time.perf_counter()
    ws: Workspace = EntityFactory.create(config)
    ws = NoisePlanner.plan(ws)
    ws = asyncio.run(ContentGenerator.generate_all(ws))

    staging = root / STAGING_DIR
    if staging.exists():
        shutil.rmtree(staging)
    try:
        WorkspaceWriter.write_to_staging(ws, staging)

        # write manifest + report into staging manifests dir, then validate incl. manifest files
        ManifestBuilder.write(ws, staging / MANIFESTS_DIR)

        # generate gold retrieval tasks atomically in staging
        try:
            dataset = GoldTaskGenerator().generate(
                ws, requested_count=config.nb_retrieval_tasks, seed=config.random_seed
            )
            write_gold(dataset, staging / GOLD_DIR)
        except (GoldGenerationError, GoldWriteError, OSError) as exc:
            raise SeedError(f"gold generation failed: {exc}") from exc

        # add the two manifest files into the workspace doc list for validation symmetry
        WorkspaceWriter.validate(staging, _augment_with_manifest_docs(ws, staging))

        # promote
        WorkspaceWriter.promote(staging, force=force)
    except Exception:
        # Spec atomicity: on any failure after retries, delete the staging folder; the
        # previous canonical workspace is untouched (promotion is the last step above).
        shutil.rmtree(staging, ignore_errors=True)
        raise
    duration = time.perf_counter() - started
    # rewrite manifest + report at the canonical location with the real run duration
    ManifestBuilder.write(ws, root / MANIFESTS_DIR, duration_s=duration)
    return ws_path


def _augment_with_manifest_docs(ws: Workspace, staging: Path) -> Workspace:
    # shallow copy; validation only reads document paths, so we add the manifest files
    ws = ws.model_copy(deep=False)
    from broker_retrieval_bench.models import Document, DocumentFormat, DocumentType, SourceSystem
    ws.documents = list(ws.documents) + [
        Document(document_id="workspace_manifest", source_system=SourceSystem.CRM,
                 path=f"{MANIFESTS_DIR}/workspace_manifest.yaml", format=DocumentFormat.YAML,
                 document_type=DocumentType.NOTE, content_summary="Workspace manifest."),
        Document(document_id="generation_report", source_system=SourceSystem.CRM,
                 path=f"{MANIFESTS_DIR}/generation_report.md", format=DocumentFormat.MD,
                 document_type=DocumentType.NOTE, content_summary="Generation report."),
    ]
    return ws

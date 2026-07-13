"""Staged workspace writing with atomic promotion."""
from __future__ import annotations

import shutil
from pathlib import Path

from broker_retrieval_bench.models import Workspace
from broker_retrieval_bench.paths import GOLD_DIR, MANIFESTS_DIR, WORKSPACE_DIR
from broker_retrieval_bench.rendering import render


class WorkspaceValidationError(Exception):
    pass


class WorkspaceWriter:
    @staticmethod
    def write_to_staging(workspace: Workspace, staging_root: Path) -> Path:
        staging_root.mkdir(parents=True, exist_ok=True)
        for doc in workspace.documents:
            render(staging_root / doc.path, doc)
        return staging_root

    @staticmethod
    def validate(staging_root: Path, workspace: Workspace) -> None:
        # every manifest path exists
        for doc in workspace.documents:
            if not (staging_root / doc.path).exists():
                raise WorkspaceValidationError(f"missing file for {doc.document_id}: {doc.path}")
        # every file on disk is represented in the manifest
        manifest_paths = {str(Path(doc.path)) for doc in workspace.documents}
        for base in (WORKSPACE_DIR, MANIFESTS_DIR):
            root = staging_root / base
            if not root.exists():
                continue
            for f in root.rglob("*"):
                if f.is_file():
                    rel = str(f.relative_to(staging_root))
                    if rel not in manifest_paths:
                        raise WorkspaceValidationError(f"orphan file not in manifest: {rel}")

    @staticmethod
    def promote(staging_root: Path, force: bool = False) -> None:
        cwd = Path.cwd()
        for sub in (WORKSPACE_DIR, MANIFESTS_DIR, GOLD_DIR):
            src = staging_root / sub
            if not src.exists():
                continue
            dst = cwd / sub
            if dst.exists():
                if not force:
                    raise WorkspaceValidationError(f"destination already exists: {dst}")
                shutil.rmtree(dst)
            shutil.move(str(src), str(dst))
        shutil.rmtree(staging_root, ignore_errors=True)

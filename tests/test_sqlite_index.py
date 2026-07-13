from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
import yaml

from broker_retrieval_bench.indexing.manifest_loader import load_manifest
from broker_retrieval_bench.indexing.sqlite_index import Fts5UnavailableError, SqliteIndex, build_index


def _tiny_manifest(tmp_path: Path):
    workspace = tmp_path / "synthetic_workspace"
    (workspace / "drive" / "clients" / "acme").mkdir(parents=True)
    doc_path = workspace / "drive" / "clients" / "acme" / "note.md"
    doc_path.write_text("Acme Ltd 2026 renewal.")
    manifest = {
        "generation_config": {},
        "clients": [],
        "accounts": [],
        "carriers": [],
        "policies": [],
        "crm_records": [],
        "email_threads": [],
        "documents": [
            {
                "document_id": "doc_acme_note",
                "source_system": "drive",
                "path": "synthetic_workspace/drive/clients/acme/note.md",
                "format": "md",
                "document_type": "note",
                "client_id": "client_acme",
                "account_id": "acct_acme_2026",
                "is_current_version": True,
                "is_distractor": False,
                "noise_tags": [],
                "content_summary": "Note",
            }
        ],
        "relationships": {},
    }
    manifest_path = tmp_path / "manifests" / "workspace_manifest.yaml"
    manifest_path.parent.mkdir(parents=True)
    manifest_path.write_text(yaml.safe_dump(manifest))
    return load_manifest(manifest_path, workspace), tmp_path


def test_build_index_creates_db_and_refuses_overwrite(tmp_path):
    manifest, workspace = _tiny_manifest(tmp_path)
    dest = tmp_path / "index.db"
    build_index(manifest, dest, workspace)
    assert dest.exists()

    with pytest.raises(FileExistsError):
        build_index(manifest, dest, workspace, force=False)


def test_build_index_force_rebuilds(tmp_path):
    manifest, workspace = _tiny_manifest(tmp_path)
    dest = tmp_path / "index.db"
    build_index(manifest, dest, workspace)
    first_mtime = dest.stat().st_mtime
    build_index(manifest, dest, workspace, force=True)
    assert dest.stat().st_mtime > first_mtime


def test_indexed_document_appears_in_fts(tmp_path):
    manifest, workspace = _tiny_manifest(tmp_path)
    dest = tmp_path / "index.db"
    build_index(manifest, dest, workspace)
    conn = sqlite3.connect(str(dest))
    rows = conn.execute(
        "SELECT document_id FROM document_fts WHERE document_fts MATCH ?",
        ("Acme",),
    ).fetchall()
    assert rows == [("doc_acme_note",)]


def test_sqlite_index_checks_fts5(tmp_path):
    index = SqliteIndex(tmp_path / "index2.db")
    try:
        index.check_fts5()
    except Fts5UnavailableError:
        pytest.skip("FTS5 not available in this Python sqlite3 build")

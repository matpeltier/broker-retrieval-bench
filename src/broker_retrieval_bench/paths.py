"""Canonical path layout for the generated workspace."""
from __future__ import annotations

from broker_retrieval_bench.models import SourceSystem

WORKSPACE_DIR = "synthetic_workspace"
MANIFESTS_DIR = "manifests"
MANIFEST_PATH = f"{MANIFESTS_DIR}/workspace_manifest.yaml"
REPORT_PATH = f"{MANIFESTS_DIR}/generation_report.md"
STAGING_DIR = ".tmp_workspace_generation"

GOLD_DIR = "gold"
GOLD_TASKS_PATH = f"{GOLD_DIR}/retrieval_tasks.yaml"
GOLD_REPORT_PATH = f"{GOLD_DIR}/task_generation_report.md"

_SOURCE_SUBDIR = {
    SourceSystem.GMAIL: "gmail",
    SourceSystem.DRIVE: "drive",
    SourceSystem.CRM: "crm",
    SourceSystem.CARRIER_PORTAL: "carrier_portal",
    SourceSystem.REGISTRY: "registry",
}


def source_dir(source: SourceSystem) -> str:
    return f"{WORKSPACE_DIR}/{_SOURCE_SUBDIR[source]}"


def client_folder(client_id: str) -> str:
    slug = client_id.removeprefix("client_")
    return f"{source_dir(SourceSystem.DRIVE)}/clients/{slug}"


# Spec 3 additions
INDEXES_DIR = "indexes"
SQLITE_INDEX_DIR = "indexes/sqlite"
SQLITE_INDEX_PATH = "indexes/sqlite/broker_workspace.db"
FAISS_INDEX_DIR = "indexes/faiss"
RUNS_DIR = "runs"
RETRIEVAL_RUNS_DIR = "runs/retrieval"
RETRIEVAL_COMPARISONS_DIR = "runs/retrieval_comparisons"

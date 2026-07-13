"""Build the workspace_manifest.yaml truth layer."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import yaml

from broker_retrieval_bench.models import Workspace
from broker_retrieval_bench.paths import MANIFEST_PATH, REPORT_PATH
from broker_retrieval_bench.manifests import report as report_mod


class ManifestBuilder:
    @staticmethod
    def build(workspace: Workspace) -> dict:
        cfg = workspace.config
        return {
            "generation_config": {
                "random_seed": cfg.random_seed,
                "nb_customers": cfg.nb_customers,
                "nb_files_per_customer": cfg.nb_files_per_customer,
                "text_model": cfg.text_model,
                "generated_at": datetime.now(timezone.utc).isoformat(),
            },
            "clients": [c.model_dump() for c in workspace.clients],
            "accounts": [a.model_dump() for a in workspace.accounts],
            "carriers": [c.model_dump() for c in workspace.carriers],
            "policies": [p.model_dump(mode="json") for p in workspace.policies],
            "crm_records": [r.model_dump(mode="json") for r in workspace.crm_records],
            "email_threads": [t.model_dump(mode="json") for t in workspace.email_threads],
            "documents": [_doc_entry(d) for d in workspace.documents],
            "relationships": _relationships(workspace),
        }

    @staticmethod
    def write(workspace: Workspace, dest_dir: Path, duration_s: float = 0.0) -> Path:
        dest_dir.mkdir(parents=True, exist_ok=True)
        manifest = ManifestBuilder.build(workspace)
        (dest_dir / "workspace_manifest.yaml").write_text(
            yaml.safe_dump(manifest, sort_keys=False, allow_unicode=True))
        (dest_dir / "generation_report.md").write_text(
            report_mod.build_report(workspace, manifest, duration_s=duration_s))
        return dest_dir / "workspace_manifest.yaml"


def _doc_entry(d) -> dict:
    data = d.model_dump(mode="json")
    # drop transient generation outputs from the manifest contract
    data.pop("payload", None)
    data.pop("text", None)
    return data


def _relationships(ws: Workspace) -> dict:
    return {
        "email_attachments": [
            {"thread_id": t.thread_id, "attachment_document_ids": t.attachment_document_ids}
            for t in ws.email_threads if t.attachment_document_ids
        ],
        "duplicates": [
            {"document_id": d.document_id, "is_duplicate_of": d.is_duplicate_of}
            for d in ws.documents if d.is_duplicate_of
        ],
        "versions": [
            {"document_id": d.document_id, "is_current_version": d.is_current_version,
             "version_id": d.version_id}
            for d in ws.documents
        ],
        "distractors": [d.document_id for d in ws.documents if d.is_distractor],
        "noise_tags": [
            {"document_id": d.document_id, "noise_tags": d.noise_tags}
            for d in ws.documents if d.noise_tags
        ],
    }

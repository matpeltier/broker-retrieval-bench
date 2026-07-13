from __future__ import annotations

import json
from pathlib import Path

import yaml

from broker_retrieval_bench.indexing.manifest_loader import load_manifest
from broker_retrieval_bench.indexing.sqlite_index import build_index
from broker_retrieval_bench.retrieval.models import RunMetrics, TaskResult
from broker_retrieval_bench.retrieval.runner import run_eval


def _build_tiny_workspace(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Return (workspace_root, manifest_path, gold_path)."""
    workspace_root = tmp_path
    workspace = workspace_root / "synthetic_workspace"
    (workspace / "drive" / "clients" / "acme" / "policies").mkdir(parents=True)
    (workspace / "drive" / "clients" / "acme" / "loss_runs").mkdir(parents=True)
    (workspace / "drive" / "clients" / "acme" / "questionnaires").mkdir(parents=True)
    (workspace / "crm" / "records").mkdir(parents=True)
    (workspace / "gmail" / "threads").mkdir(parents=True)

    (workspace / "drive" / "clients" / "acme" / "policies" / "eo_policy_2026_current.md").write_text(
        "Acme Ltd Professional Liability policy 2026 current renewal."
    )
    (workspace / "drive" / "clients" / "acme" / "policies" / "eo_policy_2025_stale.md").write_text(
        "Acme Ltd E&O policy 2025 old version."
    )
    (workspace / "drive" / "clients" / "acme" / "loss_runs" / "loss_run_2026.md").write_text(
        "Acme Ltd loss run 2026 no claims."
    )
    (workspace / "drive" / "clients" / "acme" / "questionnaires" / "questionnaire_2026.md").write_text(
        "Acme Ltd renewal questionnaire 2026."
    )
    (workspace / "crm" / "records" / "acct_acme_2026.yaml").write_text(
        "client: Acme Ltd\nrevenue: 5000000\n"
    )
    (workspace / "gmail" / "threads" / "thread_acme.eml").write_text(
        "From: broker@example.com\nTo: uw@example.com\nSubject: Acme renewal\n\nAcme renewal discussion."
    )

    manifest = {
        "generation_config": {"random_seed": 42},
        "clients": [{"client_id": "client_acme", "legal_name": "Acme Ltd"}],
        "accounts": [{"account_id": "acct_acme_2026", "client_id": "client_acme"}],
        "carriers": [{"carrier_id": "carrier_harbor", "name": "Harbor Mutual"}],
        "policies": [
            {
                "policy_id": "pol_acme_2026",
                "client_id": "client_acme",
                "carrier_id": "carrier_harbor",
                "product": "E&O",
                "effective_date": "2026-01-01",
                "expiry_date": "2026-12-31",
            },
            {
                "policy_id": "pol_acme_2025",
                "client_id": "client_acme",
                "carrier_id": "carrier_harbor",
                "product": "E&O",
                "effective_date": "2025-01-01",
                "expiry_date": "2025-12-31",
            },
        ],
        "crm_records": [],
        "email_threads": [],
        "documents": [
            {
                "document_id": "doc_policy_acme_2026_current",
                "source_system": "drive",
                "path": "synthetic_workspace/drive/clients/acme/policies/eo_policy_2026_current.md",
                "format": "md",
                "document_type": "policy",
                "client_id": "client_acme",
                "account_id": "acct_acme_2026",
                "carrier_id": "carrier_harbor",
                "policy_id": "pol_acme_2026",
                "version_id": "v2026_current",
                "is_current_version": True,
                "is_distractor": False,
                "noise_tags": [],
                "content_summary": "Current E&O policy.",
            },
            {
                "document_id": "doc_policy_acme_2025_stale",
                "source_system": "drive",
                "path": "synthetic_workspace/drive/clients/acme/policies/eo_policy_2025_stale.md",
                "format": "md",
                "document_type": "policy",
                "client_id": "client_acme",
                "account_id": "acct_acme_2026",
                "carrier_id": "carrier_harbor",
                "policy_id": "pol_acme_2025",
                "version_id": "v2025_stale",
                "is_current_version": False,
                "is_distractor": False,
                "noise_tags": ["stale_version"],
                "content_summary": "Stale E&O policy.",
            },
            {
                "document_id": "doc_loss_run_acme_2026",
                "source_system": "drive",
                "path": "synthetic_workspace/drive/clients/acme/loss_runs/loss_run_2026.md",
                "format": "md",
                "document_type": "loss_run",
                "client_id": "client_acme",
                "account_id": "acct_acme_2026",
                "is_current_version": True,
                "is_distractor": False,
                "noise_tags": [],
                "content_summary": "2026 loss run.",
            },
            {
                "document_id": "doc_questionnaire_acme_2026",
                "source_system": "drive",
                "path": "synthetic_workspace/drive/clients/acme/questionnaires/questionnaire_2026.md",
                "format": "md",
                "document_type": "questionnaire",
                "client_id": "client_acme",
                "account_id": "acct_acme_2026",
                "is_current_version": True,
                "is_distractor": False,
                "noise_tags": [],
                "content_summary": "2026 questionnaire.",
            },
            {
                "document_id": "doc_crm_acme_2026",
                "source_system": "crm",
                "path": "synthetic_workspace/crm/records/acct_acme_2026.yaml",
                "format": "yaml",
                "document_type": "crm_record",
                "client_id": "client_acme",
                "account_id": "acct_acme_2026",
                "is_current_version": True,
                "is_distractor": False,
                "noise_tags": [],
                "content_summary": "CRM record.",
            },
            {
                "document_id": "doc_email_acme",
                "source_system": "gmail",
                "path": "synthetic_workspace/gmail/threads/thread_acme.eml",
                "format": "eml",
                "document_type": "email_thread",
                "client_id": "client_acme",
                "account_id": "acct_acme_2026",
                "is_current_version": True,
                "is_distractor": False,
                "noise_tags": [],
                "content_summary": "Renewal email thread.",
            },
        ],
        "relationships": {},
    }
    manifest_path = workspace_root / "manifests" / "workspace_manifest.yaml"
    manifest_path.parent.mkdir(parents=True)
    manifest_path.write_text(yaml.safe_dump(manifest))

    gold = [
        {
            "task_id": "task_acme_submission_2026",
            "task_family": "submission_context_assembly",
            "line_of_business": "professional_liability",
            "client_id": "client_acme",
            "account_id": "acct_acme_2026",
            "target_year": 2026,
            "user_query": "Acme policy",
            "required_documents": ["doc_policy_acme_2026_current", "doc_loss_run_acme_2026"],
            "supporting_documents": ["doc_email_acme"],
            "distractor_documents": [],
            "forbidden_documents": ["doc_policy_acme_2025_stale"],
            "evaluation_notes": "Tests current-policy retrieval avoiding stale version.",
        }
    ]
    gold_path = workspace_root / "gold" / "retrieval_tasks.yaml"
    gold_path.parent.mkdir(parents=True)
    gold_path.write_text(yaml.safe_dump(gold))
    return workspace_root, manifest_path, gold_path


def test_run_eval_writes_artifacts_and_returns_run_dir(tmp_path: Path) -> None:
    workspace_root, manifest_path, gold_path = _build_tiny_workspace(tmp_path)
    manifest = load_manifest(manifest_path, workspace_root)
    index_path = workspace_root / "indexes" / "sqlite" / "broker_workspace.db"
    build_index(manifest, index_path, workspace_root)

    run_dir = tmp_path / "runs" / "retrieval" / "20260101_000000"

    returned_run_dir = run_eval(
        manifest_path=manifest_path,
        gold_path=gold_path,
        workspace_root=workspace_root,
        strategy="bm25",
        top_k=10,
        run_dir=run_dir,
    )

    assert returned_run_dir == run_dir
    assert (run_dir / "config.yaml").exists()
    assert (run_dir / "results.jsonl").exists()
    assert (run_dir / "metrics.json").exists()
    assert not (run_dir / "report.md").exists()

    config = yaml.safe_load((run_dir / "config.yaml").read_text())
    assert config["strategy"] == "bm25"
    assert config["top_k"] == 10
    assert "timestamp" in config
    assert config["manifest_path"] == str(manifest_path)
    assert config["gold_path"] == str(gold_path)
    assert config["index_path"] == str(index_path)

    results = [
        TaskResult.model_validate(json.loads(line))
        for line in (run_dir / "results.jsonl").read_text().splitlines()
    ]
    assert len(results) == 1
    assert results[0].task_id == "task_acme_submission_2026"
    assert results[0].top_k == 10
    assert all(doc.label is not None for doc in results[0].retrieved_documents)
    labels = {doc.document_id: doc.label for doc in results[0].retrieved_documents}
    assert labels.get("doc_policy_acme_2026_current") == "required"
    assert labels.get("doc_policy_acme_2025_stale") == "forbidden"

    metrics = RunMetrics.model_validate(json.loads((run_dir / "metrics.json").read_text()))
    assert metrics.num_tasks == 1
    assert "submission_context_assembly" in metrics.by_family
    assert "professional_liability" in metrics.by_line_of_business

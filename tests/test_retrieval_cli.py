"""Integration tests for the retrieval CLI commands."""
from __future__ import annotations

from pathlib import Path

import yaml
from click.testing import CliRunner

from broker_retrieval_bench.cli import cli


def _build_tiny_workspace(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Return (workspace_root, manifest_path, gold_path) for a minimal workspace."""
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


def test_cli_index_retrieve_and_eval_retrieval(tmp_path: Path, monkeypatch) -> None:
    """End-to-end CLI test for index, retrieve, and eval-retrieval commands."""
    _build_tiny_workspace(tmp_path)
    monkeypatch.chdir(tmp_path)

    runner = CliRunner()

    result = runner.invoke(cli, ["index", "--force"])
    assert result.exit_code == 0, result.output
    assert (tmp_path / "indexes" / "sqlite" / "broker_workspace.db").exists()

    result = runner.invoke(cli, ["retrieve", "--task-id", "task_acme_submission_2026", "--top-k", "10"])
    assert result.exit_code == 0, result.output
    assert "doc_policy_acme_2026_current" in result.output

    result = runner.invoke(cli, ["eval-retrieval", "--top-k", "10"])
    assert result.exit_code == 0, result.output
    run_dirs = list((tmp_path / "runs" / "retrieval").iterdir())
    assert len(run_dirs) == 1
    assert (run_dirs[0] / "config.yaml").exists()
    assert (run_dirs[0] / "results.jsonl").exists()
    assert (run_dirs[0] / "metrics.json").exists()
    assert (run_dirs[0] / "report.md").exists()

"""Integration tests for workflow CLI commands."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner

from broker_retrieval_bench.cli import cli
from broker_retrieval_bench.workflow.models import (
    SCORE_DIMENSIONS,
    ContextDocument,
    ContextLimits,
    ContextPackage,
    JudgeSuggestion,
)
from broker_retrieval_bench.workflow.runs import (
    create_workflow_run_dir,
    write_context_package,
    write_judge_suggestion,
    write_raw_output,
    write_run_config,
)


@pytest.fixture
def workflow_env():
    return {
        "OPENROUTER_API_KEY": "test-key",
        "BROKER_EVAL_MODEL": "test/eval",
        "BROKER_JUDGE_MODEL": "test/judge",
    }


class FakeClient:
    """Stub WorkflowClient that never touches the network."""

    def __init__(self, config, *, transport=None):
        self.config = config

    async def call_text(self, prompt, *, model=None):
        return "FAKE EVAL OUTPUT"

    async def call_json(self, prompt, *, model=None):
        return {
            "suggested_scores": {d: 4 for d in SCORE_DIMENSIONS},
            "critical_failure": False,
            "critical_failure_reason": "",
            "rationale": "fake rationale",
            "review_required": True,
        }


@pytest.fixture
def fake_client(monkeypatch):
    monkeypatch.setattr("broker_retrieval_bench.cli.WorkflowClient", FakeClient)


def _write_manifest(tmp_path: Path, document_ids: list[str]) -> Path:
    """Write a minimal workspace manifest YAML under tmp_path."""
    manifest_dir = tmp_path / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = manifest_dir / "workspace_manifest.yaml"
    manifest_path.write_text(
        yaml.safe_dump({"documents": [{"document_id": doc_id} for doc_id in document_ids]}),
        encoding="utf-8",
    )
    return manifest_path


def _make_retrieval_run(tmp_path: Path) -> Path:
    """Create a minimal retrieval run directory with two tasks."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()

    docs = {
        "client_a/policy.md": "Policy document for client A.\nCoverage details.\n",
        "client_b/loss_run.csv": "year,loss\n2024,0\n2025,1\n",
    }
    for rel_path, content in docs.items():
        doc_path = workspace / rel_path
        doc_path.parent.mkdir(parents=True, exist_ok=True)
        doc_path.write_text(content, encoding="utf-8")

    run_dir = tmp_path / "retrieval_run"
    run_dir.mkdir()

    records = [
        {
            "task_id": "task_a",
            "task_family": "submission_context_assembly",
            "line_of_business": "general_liability",
            "query": "Prepare renewal summary for client A.",
            "top_k": 1,
            "retrieved_documents": [
                {
                    "rank": 1,
                    "document_id": "doc_policy_a",
                    "score": 0.9,
                    "label": "required",
                    "path": "client_a/policy.md",
                    "source_system": "drive",
                    "document_type": "policy",
                    "is_current_version": True,
                }
            ],
        },
        {
            "task_id": "task_b",
            "task_family": "submission_context_assembly",
            "line_of_business": "commercial_auto",
            "query": "Prepare loss run summary for client B.",
            "top_k": 1,
            "retrieved_documents": [
                {
                    "rank": 1,
                    "document_id": "doc_loss_run_b",
                    "score": 0.8,
                    "label": "required",
                    "path": "client_b/loss_run.csv",
                    "source_system": "drive",
                    "document_type": "loss_run",
                    "is_current_version": True,
                }
            ],
        },
    ]

    with (run_dir / "results.jsonl").open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record) + "\n")

    return run_dir


def _make_context_package(task_id: str) -> ContextPackage:
    return ContextPackage(
        task_id=task_id,
        user_query="query",
        task_family="submission_context_assembly",
        line_of_business="general_liability",
        documents=[
            ContextDocument(
                document_id=f"doc_{task_id}",
                rank=1,
                retrieval_score=0.9,
                source_system="drive",
                document_type="policy",
                path=f"{task_id}.md",
                text="Document text.",
            )
        ],
        context_limits=ContextLimits(
            max_chars=60000,
            truncated=False,
            included_documents=1,
            dropped_documents=0,
        ),
    )


def test_run_workflow_happy_path(tmp_path, workflow_env, fake_client, monkeypatch):
    for k, v in workflow_env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.chdir(tmp_path)

    _write_manifest(tmp_path, ["doc_policy_a", "doc_loss_run_b"])
    retrieval_run = _make_retrieval_run(tmp_path)
    runner = CliRunner()
    res = runner.invoke(
        cli,
        [
            "run-workflow",
            "--retrieval-run",
            str(retrieval_run),
            "--workspace-dir",
            str(tmp_path / "workspace"),
        ],
    )
    assert res.exit_code == 0, res.output
    assert "Workflow run written to" in res.output

    run_dirs = list((tmp_path / "runs" / "workflow").iterdir())
    assert len(run_dirs) == 1
    run_dir = run_dirs[0]

    assert (run_dir / "config.yaml").exists()
    config_text = (run_dir / "config.yaml").read_text(encoding="utf-8")
    assert "test-key" not in config_text
    assert "eval_model" in config_text
    assert "judge_model" in config_text

    assert (run_dir / "context_packages" / "task_a.json").exists()
    assert (run_dir / "context_packages" / "task_b.json").exists()
    assert (run_dir / "raw_outputs" / "task_a.md").exists()
    assert (run_dir / "raw_outputs" / "task_b.md").exists()
    assert (run_dir / "metadata" / "task_a.json").exists()
    assert (run_dir / "metadata" / "task_b.json").exists()


def test_run_workflow_missing_config_exits_2(tmp_path, fake_client, monkeypatch):
    # Only set OPENROUTER_API_KEY; omit eval/judge models.
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.delenv("BROKER_EVAL_MODEL", raising=False)
    monkeypatch.delenv("BROKER_JUDGE_MODEL", raising=False)
    monkeypatch.chdir(tmp_path)

    retrieval_run = _make_retrieval_run(tmp_path)
    runner = CliRunner()
    res = runner.invoke(
        cli,
        [
            "run-workflow",
            "--retrieval-run",
            str(retrieval_run),
            "--workspace-dir",
            str(tmp_path / "workspace"),
        ],
    )
    assert res.exit_code == 2, res.output
    assert "configuration" in res.output.lower()


def test_run_workflow_invalid_retrieval_run(tmp_path, workflow_env, fake_client, monkeypatch):
    for k, v in workflow_env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.chdir(tmp_path)

    runner = CliRunner()
    res = runner.invoke(
        cli,
        ["run-workflow", "--retrieval-run", str(tmp_path / "does_not_exist")],
    )
    assert res.exit_code == 1, res.output


def test_run_workflow_missing_document_exits_1(tmp_path, workflow_env, fake_client, monkeypatch):
    for k, v in workflow_env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.chdir(tmp_path)

    retrieval_run = _make_retrieval_run(tmp_path)
    # Remove a referenced document so context building fails.
    (tmp_path / "workspace" / "client_a" / "policy.md").unlink()

    runner = CliRunner()
    res = runner.invoke(
        cli,
        [
            "run-workflow",
            "--retrieval-run",
            str(retrieval_run),
            "--workspace-dir",
            str(tmp_path / "workspace"),
        ],
    )
    assert res.exit_code == 1, res.output


def test_judge_workflow_happy_path(tmp_path, workflow_env, fake_client, monkeypatch):
    for k, v in workflow_env.items():
        monkeypatch.setenv(k, v)

    run_dir = create_workflow_run_dir(base_dir=tmp_path / "runs" / "workflow")
    pkg = _make_context_package("task_judge")
    write_context_package(run_dir, pkg)
    write_raw_output(run_dir, "task_judge", "fake eval output")

    runner = CliRunner()
    res = runner.invoke(cli, ["judge-workflow", "--workflow-run", str(run_dir)])
    assert res.exit_code == 0, res.output
    assert "Judge suggestions written to" in res.output

    suggestion_path = run_dir / "judge_suggestions" / "task_judge.json"
    assert suggestion_path.exists()
    suggestion = JudgeSuggestion.model_validate_json(
        suggestion_path.read_text(encoding="utf-8")
    )
    assert suggestion.task_id == "task_judge"
    for dimension in SCORE_DIMENSIONS:
        assert suggestion.suggested_scores[dimension] == 4


def test_judge_workflow_missing_raw_outputs(tmp_path, workflow_env, fake_client, monkeypatch):
    for k, v in workflow_env.items():
        monkeypatch.setenv(k, v)

    run_dir = create_workflow_run_dir(base_dir=tmp_path / "runs" / "workflow")
    pkg = _make_context_package("task_judge_missing_raw")
    write_context_package(run_dir, pkg)
    # Deliberately omit raw_outputs/<task_id>.md

    runner = CliRunner()
    res = runner.invoke(cli, ["judge-workflow", "--workflow-run", str(run_dir)])
    assert res.exit_code == 1, res.output
    assert "raw output" in res.output.lower() or "failed" in res.output.lower()


def test_judge_workflow_missing_config_exits_2(tmp_path, fake_client, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.delenv("BROKER_EVAL_MODEL", raising=False)
    monkeypatch.delenv("BROKER_JUDGE_MODEL", raising=False)

    run_dir = create_workflow_run_dir(base_dir=tmp_path / "runs" / "workflow")
    pkg = _make_context_package("task_judge")
    write_context_package(run_dir, pkg)
    write_raw_output(run_dir, "task_judge", "fake eval output")

    runner = CliRunner()
    res = runner.invoke(cli, ["judge-workflow", "--workflow-run", str(run_dir)])
    assert res.exit_code == 2, res.output
    assert "configuration" in res.output.lower()


def test_judge_workflow_no_context_packages(tmp_path, workflow_env, fake_client, monkeypatch):
    for k, v in workflow_env.items():
        monkeypatch.setenv(k, v)

    run_dir = create_workflow_run_dir(base_dir=tmp_path / "runs" / "workflow")
    runner = CliRunner()
    res = runner.invoke(cli, ["judge-workflow", "--workflow-run", str(run_dir)])
    assert res.exit_code == 1, res.output


def test_review_workflow_happy_path_with_suggestion(tmp_path, monkeypatch):
    run_dir = create_workflow_run_dir(base_dir=tmp_path / "runs" / "workflow")
    pkg = _make_context_package("task_review")
    write_context_package(run_dir, pkg)

    suggestion = JudgeSuggestion(
        task_id="task_review",
        suggested_scores={d: 3 for d in SCORE_DIMENSIONS},
        critical_failure=False,
        critical_failure_reason="",
        rationale="suggested rationale",
        review_required=True,
    )
    write_judge_suggestion(run_dir, suggestion)

    runner = CliRunner()
    res = runner.invoke(cli, ["review-workflow", "--workflow-run", str(run_dir)])
    assert res.exit_code == 0, res.output
    assert "Review file at" in res.output

    csv_path = run_dir / "reviewed_scores.csv"
    assert csv_path.exists()

    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)

    assert reader.fieldnames == [
        "task_id",
        "task_family",
        "line_of_business",
        *SCORE_DIMENSIONS,
        "critical_failure",
        "critical_failure_reason",
        "review_notes",
        "review_status",
    ]
    assert len(rows) == 1
    assert rows[0]["task_id"] == "task_review"
    assert rows[0]["review_status"] == "suggested"
    assert rows[0]["field_extraction"] == "3"


def test_review_workflow_happy_path_needs_review(tmp_path, monkeypatch):
    run_dir = create_workflow_run_dir(base_dir=tmp_path / "runs" / "workflow")
    pkg = _make_context_package("task_review_no_suggest")
    write_context_package(run_dir, pkg)

    runner = CliRunner()
    res = runner.invoke(cli, ["review-workflow", "--workflow-run", str(run_dir)])
    assert res.exit_code == 0, res.output

    csv_path = run_dir / "reviewed_scores.csv"
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))

    assert len(rows) == 1
    assert rows[0]["task_id"] == "task_review_no_suggest"
    assert rows[0]["review_status"] == "needs_review"
    assert rows[0]["field_extraction"] == ""


def test_review_workflow_no_context_packages(tmp_path, monkeypatch):
    run_dir = create_workflow_run_dir(base_dir=tmp_path / "runs" / "workflow")
    # Remove context_packages dir to trigger the error.
    import shutil

    shutil.rmtree(run_dir / "context_packages")

    runner = CliRunner()
    res = runner.invoke(cli, ["review-workflow", "--workflow-run", str(run_dir)])
    assert res.exit_code == 1, res.output


def _make_report_run_dir(tmp_path: Path) -> Path:
    run_dir = create_workflow_run_dir(base_dir=tmp_path / "runs" / "workflow")
    config = {
        "eval_model": "test/eval",
        "judge_model": "test/judge",
        "openrouter_base_url": "https://openrouter.ai/api/v1",
        "gen_concurrency": 3,
        "max_context_chars": 60000,
        "max_tasks": None,
        "top_k": 10,
        "retrieval_run_path": "/tmp/results.jsonl",
        "workspace_dir": ".",
        "created_at": "2026-01-01T00:00:00+00:00",
    }
    (run_dir / "config.yaml").write_text(
        "\n".join(f"{k}: {v}" for k, v in config.items()), encoding="utf-8"
    )

    csv_path = run_dir / "reviewed_scores.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=[
            "task_id",
            "task_family",
            "line_of_business",
            *SCORE_DIMENSIONS,
            "critical_failure",
            "critical_failure_reason",
            "review_notes",
            "review_status",
        ])
        writer.writeheader()
        writer.writerow({
            "task_id": "task_report_a",
            "task_family": "submission_context_assembly",
            "line_of_business": "general_liability",
            **{d: "4" for d in SCORE_DIMENSIONS},
            "critical_failure": "false",
            "critical_failure_reason": "",
            "review_notes": "good",
            "review_status": "reviewed",
        })
        writer.writerow({
            "task_id": "task_report_b",
            "task_family": "submission_context_assembly",
            "line_of_business": "commercial_auto",
            **{d: "5" for d in SCORE_DIMENSIONS},
            "critical_failure": "false",
            "critical_failure_reason": "",
            "review_notes": "excellent",
            "review_status": "reviewed",
        })

    return run_dir


def test_report_workflow_happy_path(tmp_path, monkeypatch):
    run_dir = _make_report_run_dir(tmp_path)

    runner = CliRunner()
    res = runner.invoke(cli, ["report-workflow", "--workflow-run", str(run_dir)])
    assert res.exit_code == 0, res.output
    assert "Report for" in res.output
    assert "report.md" in res.output

    assert (run_dir / "metrics.json").exists()
    assert (run_dir / "report.md").exists()
    assert (run_dir / "scores_by_task.csv").exists()
    assert (run_dir / "scores_by_dimension.csv").exists()

    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["count_reviewed_tasks"] == 2
    assert metrics["average_total_score"] == ((4 * 7 + 5 * 7) / 2)


def test_report_workflow_no_reviewed_rows(tmp_path, monkeypatch):
    run_dir = _make_report_run_dir(tmp_path)
    csv_path = run_dir / "reviewed_scores.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=[
            "task_id",
            "task_family",
            "line_of_business",
            *SCORE_DIMENSIONS,
            "critical_failure",
            "critical_failure_reason",
            "review_notes",
            "review_status",
        ])
        writer.writeheader()
        writer.writerow({
            "task_id": "task_only_suggested",
            "task_family": "submission_context_assembly",
            "line_of_business": "general_liability",
            **{d: "4" for d in SCORE_DIMENSIONS},
            "critical_failure": "false",
            "critical_failure_reason": "",
            "review_notes": "",
            "review_status": "suggested",
        })

    runner = CliRunner()
    res = runner.invoke(cli, ["report-workflow", "--workflow-run", str(run_dir)])
    assert res.exit_code == 1, res.output


def test_report_workflow_invalid_score(tmp_path, monkeypatch):
    run_dir = _make_report_run_dir(tmp_path)
    csv_path = run_dir / "reviewed_scores.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=[
            "task_id",
            "task_family",
            "line_of_business",
            *SCORE_DIMENSIONS,
            "critical_failure",
            "critical_failure_reason",
            "review_notes",
            "review_status",
        ])
        writer.writeheader()
        writer.writerow({
            "task_id": "task_bad",
            "task_family": "submission_context_assembly",
            "line_of_business": "general_liability",
            **{d: "not-a-number" for d in SCORE_DIMENSIONS},
            "critical_failure": "false",
            "critical_failure_reason": "",
            "review_notes": "",
            "review_status": "reviewed",
        })

    runner = CliRunner()
    res = runner.invoke(cli, ["report-workflow", "--workflow-run", str(run_dir)])
    assert res.exit_code == 1, res.output

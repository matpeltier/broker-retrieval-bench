"""Integration tests for the retrieval CLI commands."""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner

from broker_retrieval_bench.cli import cli
from broker_retrieval_bench.retrieval.metrics import aggregate
from broker_retrieval_bench.retrieval.models import RetrievedDocument, TaskMetrics, TaskResult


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


class _FakeEmbeddingClient:
    """Deterministic async stub that returns L2-normalized vectors."""

    def __init__(self, dim: int = 8) -> None:
        self.dim = dim

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for i in range(len(texts)):
            vec = [0.0] * self.dim
            vec[i % self.dim] = 1.0
            vectors.append(vec)
        return vectors

    async def embed_query(self, query: str) -> list[float]:
        return [1.0] + [0.0] * (self.dim - 1)


@pytest.fixture
def fake_embedding_client():
    return _FakeEmbeddingClient(dim=8)


def _patch_embedding_client(monkeypatch, fake):
    """Patch the CLI's EmbeddingClient and the VectorRetriever default factory."""
    monkeypatch.setattr(
        "broker_retrieval_bench.cli.EmbeddingClient",
        lambda *args, **kwargs: fake,
    )
    monkeypatch.setattr(
        "broker_retrieval_bench.retrieval.vector_retriever._default_client",
        lambda: fake,
    )


def _set_embedding_env(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("BROKER_EMBEDDING_MODEL", "test-model")


def test_index_strategy_vector_builds_faiss(tmp_path: Path, monkeypatch, fake_embedding_client) -> None:
    """`index --strategy vector --force` builds only the FAISS index."""
    _build_tiny_workspace(tmp_path)
    monkeypatch.chdir(tmp_path)
    _patch_embedding_client(monkeypatch, fake_embedding_client)
    _set_embedding_env(monkeypatch)

    runner = CliRunner()
    result = runner.invoke(cli, ["index", "--strategy", "vector", "--force"])
    assert result.exit_code == 0, result.output
    assert (tmp_path / "indexes" / "faiss" / "documents.faiss").exists()
    assert not (tmp_path / "indexes" / "sqlite" / "broker_workspace.db").exists()


def test_index_strategy_hybrid_builds_both(tmp_path: Path, monkeypatch, fake_embedding_client) -> None:
    """`index --strategy hybrid --force` builds both SQLite and FAISS indexes."""
    _build_tiny_workspace(tmp_path)
    monkeypatch.chdir(tmp_path)
    _patch_embedding_client(monkeypatch, fake_embedding_client)
    _set_embedding_env(monkeypatch)

    runner = CliRunner()
    result = runner.invoke(cli, ["index", "--strategy", "hybrid", "--force"])
    assert result.exit_code == 0, result.output
    assert (tmp_path / "indexes" / "sqlite" / "broker_workspace.db").exists()
    assert (tmp_path / "indexes" / "faiss" / "documents.faiss").exists()


def test_retrieve_strategy_vector_prints_vector_score(tmp_path: Path, monkeypatch, fake_embedding_client) -> None:
    """`retrieve --strategy vector` prints the vector_score column."""
    _build_tiny_workspace(tmp_path)
    monkeypatch.chdir(tmp_path)
    _patch_embedding_client(monkeypatch, fake_embedding_client)
    _set_embedding_env(monkeypatch)

    runner = CliRunner()
    result = runner.invoke(cli, ["index", "--strategy", "vector", "--force"])
    assert result.exit_code == 0, result.output

    result = runner.invoke(
        cli, ["retrieve", "--strategy", "vector", "--task-id", "task_acme_submission_2026", "--top-k", "10"]
    )
    assert result.exit_code == 0, result.output
    assert "vector_score" in result.output
    assert "doc_policy_acme_2026_current" in result.output


def test_retrieve_strategy_hybrid_prints_fused(tmp_path: Path, monkeypatch, fake_embedding_client) -> None:
    """`retrieve --strategy hybrid` prints bm25_rank, vector_rank, and hybrid_score."""
    _build_tiny_workspace(tmp_path)
    monkeypatch.chdir(tmp_path)
    _patch_embedding_client(monkeypatch, fake_embedding_client)
    _set_embedding_env(monkeypatch)

    runner = CliRunner()
    result = runner.invoke(cli, ["index", "--strategy", "hybrid", "--force"])
    assert result.exit_code == 0, result.output

    result = runner.invoke(
        cli, ["retrieve", "--strategy", "hybrid", "--task-id", "task_acme_submission_2026", "--top-k", "10"]
    )
    assert result.exit_code == 0, result.output
    assert "bm25_rank" in result.output
    assert "vector_rank" in result.output
    assert "hybrid_score" in result.output


def test_eval_retrieval_strategy_vector_writes_run(tmp_path: Path, monkeypatch, fake_embedding_client) -> None:
    """`eval-retrieval --strategy vector` writes a run directory with strategy: vector."""
    _build_tiny_workspace(tmp_path)
    monkeypatch.chdir(tmp_path)
    _patch_embedding_client(monkeypatch, fake_embedding_client)
    _set_embedding_env(monkeypatch)

    runner = CliRunner()
    result = runner.invoke(cli, ["index", "--strategy", "vector", "--force"])
    assert result.exit_code == 0, result.output

    result = runner.invoke(cli, ["eval-retrieval", "--strategy", "vector", "--top-k", "10"])
    assert result.exit_code == 0, result.output
    run_dirs = list((tmp_path / "runs" / "retrieval").iterdir())
    assert len(run_dirs) == 1
    config = yaml.safe_load((run_dirs[0] / "config.yaml").read_text())
    assert config["strategy"] == "vector"


def test_eval_retrieval_strategy_hybrid_writes_run(tmp_path: Path, monkeypatch, fake_embedding_client) -> None:
    """`eval-retrieval --strategy hybrid` writes a run directory with strategy: hybrid."""
    _build_tiny_workspace(tmp_path)
    monkeypatch.chdir(tmp_path)
    _patch_embedding_client(monkeypatch, fake_embedding_client)
    _set_embedding_env(monkeypatch)

    runner = CliRunner()
    result = runner.invoke(cli, ["index", "--strategy", "hybrid", "--force"])
    assert result.exit_code == 0, result.output

    result = runner.invoke(cli, ["eval-retrieval", "--strategy", "hybrid", "--top-k", "10"])
    assert result.exit_code == 0, result.output
    run_dirs = list((tmp_path / "runs" / "retrieval").iterdir())
    assert len(run_dirs) == 1
    config = yaml.safe_load((run_dirs[0] / "config.yaml").read_text())
    assert config["strategy"] == "hybrid"


def test_index_strategy_vector_missing_env_raises(tmp_path: Path, monkeypatch) -> None:
    """`index --strategy vector` without env vars fails with a clear error."""
    _build_tiny_workspace(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    monkeypatch.setenv("BROKER_EMBEDDING_MODEL", "")

    runner = CliRunner()
    result = runner.invoke(cli, ["index", "--strategy", "vector"])
    assert result.exit_code != 0
    assert result.exception is not None
    assert "Missing required environment variables" in result.output


def _make_run_dir(tmp_path: Path, strategy: str, name: str) -> Path:
    """Create a minimal retrieval run directory for the compare-retrieval CLI tests."""
    run_dir = tmp_path / "runs" / "retrieval" / name
    run_dir.mkdir(parents=True)
    config = {
        "strategy": strategy,
        "top_k": 10,
        "timestamp": "2026-01-01T00:00:00+00:00",
        "index_path": str(tmp_path / "indexes"),
        "manifest_path": str(tmp_path / "manifest.yaml"),
        "gold_path": str(tmp_path / "gold.yaml"),
    }
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")

    result = TaskResult(
        task_id="task_1",
        task_family="submission_context_assembly",
        line_of_business="professional_liability",
        query="query",
        top_k=10,
        retrieved_documents=[
            RetrievedDocument(
                document_id="doc_1",
                rank=1,
                score=1.0,
                path="synthetic_workspace/drive/doc.md",
                source_system="drive",
                document_type="policy",
                label="required" if strategy != "bm25" else None,
            )
        ],
        metrics=TaskMetrics(
            recall_at_5=1.0,
            recall_at_10=1.0,
            mrr_at_10=1.0,
            ndcg_at_10=1.0,
            has_forbidden_at_10=False,
            has_wrong_version_at_10=False,
            has_wrong_version_at_1=False,
            has_wrong_version_at_3=False,
            has_wrong_version_at_5=False,
            stale_documents_in_top_10=0,
            noise_at_10=0.0,
        ),
    )

    metrics_path = run_dir / "metrics.json"
    metrics_path.write_text(aggregate([result]).model_dump_json(indent=2), encoding="utf-8")

    results_path = run_dir / "results.jsonl"
    with results_path.open("w", encoding="utf-8") as fh:
        fh.write(result.model_dump_json() + "\n")

    return run_dir


def test_compare_retrieval_writes_comparison(tmp_path: Path, monkeypatch) -> None:
    """`compare-retrieval --runs a --runs b` writes a comparison report."""
    monkeypatch.chdir(tmp_path)
    bm25_dir = _make_run_dir(tmp_path, "bm25", "bm25")
    vector_dir = _make_run_dir(tmp_path, "vector", "vector")

    runner = CliRunner()
    result = runner.invoke(
        cli, ["compare-retrieval", "--runs", str(bm25_dir), "--runs", str(vector_dir)]
    )
    assert result.exit_code == 0, result.output
    comparison_dirs = list((tmp_path / "runs" / "retrieval_comparisons").iterdir())
    assert len(comparison_dirs) == 1
    assert (comparison_dirs[0] / "comparison.md").exists()
    assert str(comparison_dirs[0]) in result.output


def test_compare_retrieval_too_few_runs_errors(tmp_path: Path, monkeypatch) -> None:
    """`compare-retrieval` with a single run raises an error."""
    monkeypatch.chdir(tmp_path)
    bm25_dir = _make_run_dir(tmp_path, "bm25", "bm25")

    runner = CliRunner()
    result = runner.invoke(cli, ["compare-retrieval", "--runs", str(bm25_dir)])
    assert result.exit_code != 0
    assert "at least two" in result.output.lower()

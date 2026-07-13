from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np
import pytest
import yaml

from broker_retrieval_bench.indexing.manifest_loader import load_manifest
from broker_retrieval_bench.indexing.vector_index import VectorIndexError, build_vector_index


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


@pytest.fixture
def fake_embedding_client():
    return _FakeEmbeddingClient(dim=8)


def _build_tiny_workspace(tmp_path: Path) -> tuple[Path, Path]:
    """Return (workspace_root, manifest) for a 3-document workspace."""
    workspace_root = tmp_path
    workspace = workspace_root / "synthetic_workspace"
    (workspace / "drive" / "clients" / "acme" / "policies").mkdir(parents=True)
    (workspace / "drive" / "clients" / "acme" / "loss_runs").mkdir(parents=True)

    (workspace / "drive" / "clients" / "acme" / "policies" / "eo_policy_2026_current.md").write_text(
        "Acme Ltd Professional Liability policy 2026 current renewal."
    )
    (workspace / "drive" / "clients" / "acme" / "policies" / "eo_policy_2025_stale.md").write_text(
        "Acme Ltd E&O policy 2025 old version."
    )
    (workspace / "drive" / "clients" / "acme" / "loss_runs" / "loss_run_2026.md").write_text(
        "Acme Ltd loss run 2026 no claims."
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
        ],
        "relationships": {},
    }
    manifest_path = workspace_root / "manifests" / "workspace_manifest.yaml"
    manifest_path.parent.mkdir(parents=True)
    manifest_path.write_text(yaml.safe_dump(manifest))
    return workspace_root, load_manifest(manifest_path, workspace_root)


def test_build_vector_index_creates_all_artifacts(tmp_path: Path, fake_embedding_client) -> None:
    workspace_root, manifest = _build_tiny_workspace(tmp_path)
    dest_dir = tmp_path / "indexes" / "faiss"

    returned = build_vector_index(
        manifest,
        dest_dir,
        workspace_root,
        embedding_client=fake_embedding_client,
        embedding_model="fake-model",
    )

    assert returned == dest_dir
    assert (dest_dir / "documents.faiss").exists()
    assert (dest_dir / "embeddings.npy").exists()
    assert (dest_dir / "document_ids.json").exists()
    assert (dest_dir / "metadata.json").exists()
    assert (dest_dir / "config.yaml").exists()

    document_ids = json.loads((dest_dir / "document_ids.json").read_text())
    assert len(document_ids) == len(manifest.documents)
    assert document_ids == [doc.document_id for doc in manifest.documents]


def test_build_vector_index_metadata_records_model_dim_normalized(
    tmp_path: Path, fake_embedding_client
) -> None:
    workspace_root, manifest = _build_tiny_workspace(tmp_path)
    dest_dir = tmp_path / "indexes" / "faiss"

    build_vector_index(
        manifest,
        dest_dir,
        workspace_root,
        embedding_client=fake_embedding_client,
        embedding_model="fake-model",
    )

    metadata = json.loads((dest_dir / "metadata.json").read_text())
    assert metadata["embedding_model"] == "fake-model"
    assert metadata["dimensions"] == 8
    assert metadata["normalized"] is True
    assert metadata["similarity_metric"] == "inner_product"
    assert metadata["count"] == len(manifest.documents)

    config = yaml.safe_load((dest_dir / "config.yaml").read_text())
    assert config["embedding_model"] == "fake-model"
    assert config["dimensions"] == 8
    assert config["normalized"] is True
    assert config["similarity_metric"] == "inner_product"
    assert "timestamp" in config


def test_build_vector_index_refuses_existing_without_force(
    tmp_path: Path, fake_embedding_client
) -> None:
    workspace_root, manifest = _build_tiny_workspace(tmp_path)
    dest_dir = tmp_path / "indexes" / "faiss"

    build_vector_index(
        manifest,
        dest_dir,
        workspace_root,
        embedding_client=fake_embedding_client,
        embedding_model="fake-model",
    )

    with pytest.raises(FileExistsError):
        build_vector_index(
            manifest,
            dest_dir,
            workspace_root,
            embedding_client=fake_embedding_client,
            embedding_model="fake-model",
        )


def test_build_vector_index_force_rebuilds(tmp_path: Path, fake_embedding_client) -> None:
    workspace_root, manifest = _build_tiny_workspace(tmp_path)
    dest_dir = tmp_path / "indexes" / "faiss"

    build_vector_index(
        manifest,
        dest_dir,
        workspace_root,
        embedding_client=fake_embedding_client,
        embedding_model="fake-model",
    )
    first_mtime = (dest_dir / "documents.faiss").stat().st_mtime

    build_vector_index(
        manifest,
        dest_dir,
        workspace_root,
        embedding_client=fake_embedding_client,
        embedding_model="fake-model",
        force=True,
    )
    assert (dest_dir / "documents.faiss").exists()
    assert (dest_dir / "documents.faiss").stat().st_mtime > first_mtime


def test_build_vector_index_faiss_searchable(tmp_path: Path, fake_embedding_client) -> None:
    workspace_root, manifest = _build_tiny_workspace(tmp_path)
    dest_dir = tmp_path / "indexes" / "faiss"

    build_vector_index(
        manifest,
        dest_dir,
        workspace_root,
        embedding_client=fake_embedding_client,
        embedding_model="fake-model",
    )

    index = faiss.read_index(str(dest_dir / "documents.faiss"))
    assert index.ntotal == len(manifest.documents)

    embeddings = np.load(dest_dir / "embeddings.npy")
    assert embeddings.shape == (len(manifest.documents), 8)


def test_build_vector_index_empty_text_raises(tmp_path: Path, fake_embedding_client) -> None:
    workspace_root = tmp_path
    workspace = workspace_root / "synthetic_workspace"
    (workspace / "drive").mkdir(parents=True)
    empty_path = workspace / "drive" / "empty.md"
    empty_path.write_text("   \n")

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
                "document_id": "doc_empty",
                "source_system": "drive",
                "path": "synthetic_workspace/drive/empty.md",
                "format": "md",
                "document_type": "note",
                "is_current_version": True,
                "is_distractor": False,
                "noise_tags": [],
                "content_summary": "Empty doc.",
            }
        ],
        "relationships": {},
    }
    manifest_path = workspace_root / "manifests" / "workspace_manifest.yaml"
    manifest_path.parent.mkdir(parents=True)
    manifest_path.write_text(yaml.safe_dump(manifest))
    loaded = load_manifest(manifest_path, workspace_root)

    dest_dir = tmp_path / "indexes" / "faiss"
    with pytest.raises(VectorIndexError):
        build_vector_index(
            loaded,
            dest_dir,
            workspace_root,
            embedding_client=fake_embedding_client,
            embedding_model="fake-model",
        )

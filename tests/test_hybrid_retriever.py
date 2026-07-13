"""Tests for HybridRetriever."""
from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np
import pytest

from broker_retrieval_bench.indexing.manifest_loader import DocumentRecord, ManifestData
from broker_retrieval_bench.indexing.sqlite_index import build_index
from broker_retrieval_bench.retrieval.embedding_config import EmbeddingConfig
from broker_retrieval_bench.retrieval.hybrid_retriever import HybridRetriever
from broker_retrieval_bench.retrieval.models import MetadataFilters


class _FakeEmbeddingClient:
    """Returns a fixed query vector so FAISS rankings are deterministic."""

    async def embed_query(self, query: str) -> list[float]:
        return [1.0, 0.0, 0.0, 0.0]

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]


def _config(**overrides: int) -> EmbeddingConfig:
    kwargs = {
        "openrouter_api_key": "test-key",
        "embedding_model": "test-model",
        "hybrid_rrf_k": 60,
        "hybrid_bm25_candidates": 50,
        "hybrid_vector_candidates": 50,
    }
    kwargs.update(overrides)
    return EmbeddingConfig(**kwargs)


def _manifest(docs_info: list[dict]) -> ManifestData:
    records: list[DocumentRecord] = []
    by_id: dict[str, DocumentRecord] = {}
    for info in docs_info:
        record = DocumentRecord(**info)
        records.append(record)
        by_id[record.document_id] = record
    return ManifestData(documents=records, by_id=by_id, raw={})


def _build_faiss(faiss_dir: Path, vectors: list[list[float]], doc_ids: list[str]) -> None:
    faiss_dir.mkdir(parents=True, exist_ok=True)
    arr = np.array(vectors, dtype="float32")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    arr /= norms

    index = faiss.IndexFlatIP(arr.shape[1])
    index.add(arr)
    faiss.write_index(index, str(faiss_dir / "documents.faiss"))

    (faiss_dir / "document_ids.json").write_text(json.dumps(doc_ids, indent=2))
    (faiss_dir / "metadata.json").write_text(
        json.dumps(
            {
                "embedding_model": "test-model",
                "dimensions": arr.shape[1],
                "normalized": True,
                "similarity_metric": "inner_product",
                "count": len(doc_ids),
            },
            indent=2,
        )
    )


def _setup(tmp_path: Path) -> tuple[Path, ManifestData]:
    """Create a SQLite + FAISS index pair where BM25 ranks [A,B,C] and vector ranks [B,A,D]."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "drive").mkdir(parents=True)

    index_root = tmp_path / "indexes"
    sqlite_path = index_root / "sqlite" / "broker_workspace.db"
    faiss_dir = index_root / "faiss"

    docs_info = [
        {
            "document_id": "doc_a",
            "source_system": "drive",
            "path": "drive/doc_a.md",
            "format": "md",
            "document_type": "policy",
            "client_id": "client_x",
            "line_of_business": "eo",
        },
        {
            "document_id": "doc_b",
            "source_system": "drive",
            "path": "drive/doc_b.md",
            "format": "md",
            "document_type": "policy",
            "client_id": "client_y",
            "line_of_business": "eo",
        },
        {
            "document_id": "doc_c",
            "source_system": "drive",
            "path": "drive/doc_c.md",
            "format": "md",
            "document_type": "policy",
            "client_id": "client_y",
            "line_of_business": "eo",
        },
        {
            "document_id": "doc_d",
            "source_system": "drive",
            "path": "drive/doc_d.md",
            "format": "md",
            "document_type": "policy",
            "client_id": "client_y",
            "line_of_business": "eo",
        },
    ]

    # BM25 ordering A > B is driven by term frequency; C and D do not match "policy".
    (workspace / "drive" / "doc_a.md").write_text("policy policy policy\n")
    (workspace / "drive" / "doc_b.md").write_text("policy policy\n")
    (workspace / "drive" / "doc_c.md").write_text("other\n")
    (workspace / "drive" / "doc_d.md").write_text("other\n")

    manifest = _manifest(docs_info)
    build_index(manifest, sqlite_path, workspace)

    # Vector ordering B > C > A > D for the fake query vector.
    vectors = [
        [0.9, 0.1, 0.0, 0.0],   # A
        [1.0, 0.0, 0.0, 0.0],   # B
        [0.95, 0.05, 0.0, 0.0],  # C
        [0.8, 0.2, 0.0, 0.0],   # D
    ]
    _build_faiss(faiss_dir, vectors, ["doc_a", "doc_b", "doc_c", "doc_d"])

    return index_root, manifest


def test_hybrid_fuses_overlapping_rankings(tmp_path: Path):
    index_root, manifest = _setup(tmp_path)
    retriever = HybridRetriever(
        index_root,
        manifest,
        embedding_client=_FakeEmbeddingClient(),
        config=_config(),
    )

    results = retriever.retrieve("policy", MetadataFilters(), top_k=10)
    ids = [r.document_id for r in results]

    assert ids[:2] == ["doc_b", "doc_a"]
    assert "doc_c" in ids
    assert "doc_d" in ids

    doc_b = next(r for r in results if r.document_id == "doc_b")
    assert doc_b.rank == 1
    assert doc_b.hybrid_score is not None
    assert doc_b.bm25_rank == 2
    assert doc_b.vector_rank == 1

    doc_a = next(r for r in results if r.document_id == "doc_a")
    assert doc_a.rank == 2
    assert doc_a.bm25_rank == 1
    assert doc_a.vector_rank == 3


def test_hybrid_respects_top_k(tmp_path: Path):
    index_root, manifest = _setup(tmp_path)
    retriever = HybridRetriever(
        index_root,
        manifest,
        embedding_client=_FakeEmbeddingClient(),
        config=_config(),
    )

    results = retriever.retrieve("policy", MetadataFilters(), top_k=2)
    assert len(results) == 2
    assert results[0].rank == 1
    assert results[1].rank == 2


def test_hybrid_applies_metadata_filters(tmp_path: Path):
    index_root, manifest = _setup(tmp_path)
    retriever = HybridRetriever(
        index_root,
        manifest,
        embedding_client=_FakeEmbeddingClient(),
        config=_config(),
    )

    results = retriever.retrieve(
        "policy",
        MetadataFilters(client_id="client_y"),
        top_k=10,
    )
    ids = [r.document_id for r in results]

    assert "doc_a" not in ids
    assert "doc_b" in ids


def test_hybrid_uses_candidate_limits(tmp_path: Path):
    index_root, manifest = _setup(tmp_path)
    retriever = HybridRetriever(
        index_root,
        manifest,
        embedding_client=_FakeEmbeddingClient(),
        config=_config(hybrid_bm25_candidates=1, hybrid_vector_candidates=1),
    )

    results = retriever.retrieve("policy", MetadataFilters(), top_k=10)
    ids = [r.document_id for r in results]

    assert set(ids) == {"doc_a", "doc_b"}

    doc_a = next(r for r in results if r.document_id == "doc_a")
    assert doc_a.bm25_rank == 1
    assert doc_a.vector_rank is None

    doc_b = next(r for r in results if r.document_id == "doc_b")
    assert doc_b.vector_rank == 1
    assert doc_b.bm25_rank is None


def test_hybrid_missing_bm25_index_raises(tmp_path: Path):
    index_root = tmp_path / "indexes"
    faiss_dir = index_root / "faiss"
    _build_faiss(faiss_dir, [[1.0, 0.0, 0.0, 0.0]], ["doc_a"])
    manifest = _manifest(
        [
            {
                "document_id": "doc_a",
                "source_system": "drive",
                "path": "drive/doc_a.md",
                "format": "md",
                "document_type": "policy",
            }
        ]
    )

    with pytest.raises(FileNotFoundError, match="sqlite"):
        HybridRetriever(
            index_root,
            manifest,
            embedding_client=_FakeEmbeddingClient(),
            config=_config(),
        )


def test_hybrid_missing_faiss_index_raises(tmp_path: Path):
    index_root = tmp_path / "indexes"
    sqlite_path = index_root / "sqlite" / "broker_workspace.db"
    sqlite_path.parent.mkdir(parents=True)
    sqlite_path.touch()
    manifest = ManifestData(documents=[], by_id={}, raw={})

    with pytest.raises(FileNotFoundError, match="faiss"):
        HybridRetriever(index_root, manifest, config=_config())


def test_hybrid_both_empty_returns_empty(tmp_path: Path):
    index_root, manifest = _setup(tmp_path)
    retriever = HybridRetriever(
        index_root,
        manifest,
        embedding_client=_FakeEmbeddingClient(),
        config=_config(),
    )

    results = retriever.retrieve(
        "policy",
        MetadataFilters(client_id="no_such_client"),
        top_k=10,
    )
    assert results == []

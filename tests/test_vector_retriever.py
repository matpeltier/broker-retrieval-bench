"""Tests for VectorRetriever."""
from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np
import pytest

from broker_retrieval_bench.indexing.manifest_loader import DocumentRecord, ManifestData
from broker_retrieval_bench.retrieval.models import MetadataFilters
from broker_retrieval_bench.retrieval.vector_retriever import VectorRetriever


class _FakeEmbeddingClient:
    def __init__(self, vector: list[float]):
        self._vector = vector

    async def embed_query(self, query: str) -> list[float]:
        return self._vector

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._vector for _ in texts]


def _build_index(tmp_path: Path, vectors: list[list[float]], doc_ids: list[str]) -> Path:
    index_root = tmp_path / "faiss"
    index_root.mkdir(parents=True)

    arr = np.array(vectors, dtype="float32")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    arr /= norms

    index = faiss.IndexFlatIP(arr.shape[1])
    index.add(arr)
    faiss.write_index(index, str(index_root / "documents.faiss"))

    (index_root / "document_ids.json").write_text(json.dumps(doc_ids, indent=2))
    (index_root / "metadata.json").write_text(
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
    return index_root


def _manifest(
    doc_ids: list[str],
    client_ids: list[str | None],
    lines_of_business: list[str | None],
) -> ManifestData:
    records: list[DocumentRecord] = []
    by_id: dict[str, DocumentRecord] = {}
    for doc_id, client_id, lob in zip(doc_ids, client_ids, lines_of_business):
        record = DocumentRecord(
            document_id=doc_id,
            source_system="drive",
            path=f"drive/{doc_id}.md",
            format="md",
            document_type="policy",
            client_id=client_id,
            line_of_business=lob,
        )
        records.append(record)
        by_id[doc_id] = record
    return ManifestData(documents=records, by_id=by_id, raw={})


def test_vector_retrieve_returns_ranked_docs(tmp_path: Path):
    doc_ids = ["doc_a", "doc_b", "doc_c"]
    vectors = [
        [1.0, 0.0, 0.0, 0.0],
        [0.9, 0.1, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
    ]
    query_vec = [0.9, 0.1, 0.0, 0.0]
    index_root = _build_index(tmp_path, vectors, doc_ids)
    manifest = _manifest(
        doc_ids,
        client_ids=["client_a", "client_b", "client_c"],
        lines_of_business=["eo", "eo", "eo"],
    )
    retriever = VectorRetriever(
        index_root, manifest, embedding_client=_FakeEmbeddingClient(query_vec)
    )
    results = retriever.retrieve("query", MetadataFilters(), top_k=10)

    assert [r.document_id for r in results] == ["doc_b", "doc_a", "doc_c"]
    assert results[0].rank == 1
    assert results[0].vector_rank == 1
    assert results[0].vector_score is not None
    assert results[0].score == results[0].vector_score
    assert results[0].line_of_business == "eo"


def test_vector_retrieve_applies_metadata_filters(tmp_path: Path):
    doc_ids = ["doc_a", "doc_b", "doc_c"]
    vectors = [
        [1.0, 0.0, 0.0, 0.0],
        [0.9, 0.1, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
    ]
    query_vec = [0.9, 0.1, 0.0, 0.0]
    index_root = _build_index(tmp_path, vectors, doc_ids)
    manifest = _manifest(
        doc_ids,
        client_ids=["client_a", "client_b", "client_c"],
        lines_of_business=["eo", "eo", "eo"],
    )
    retriever = VectorRetriever(
        index_root, manifest, embedding_client=_FakeEmbeddingClient(query_vec)
    )
    results = retriever.retrieve(
        "query",
        MetadataFilters(client_id="client_a"),
        top_k=10,
    )

    ids = [r.document_id for r in results]
    assert "doc_a" in ids
    assert "doc_b" not in ids


def test_vector_retrieve_respects_top_k(tmp_path: Path):
    doc_ids = ["doc_a", "doc_b", "doc_c"]
    vectors = [
        [1.0, 0.0, 0.0, 0.0],
        [0.9, 0.1, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
    ]
    query_vec = [0.9, 0.1, 0.0, 0.0]
    index_root = _build_index(tmp_path, vectors, doc_ids)
    manifest = _manifest(
        doc_ids,
        client_ids=["client_a", "client_b", "client_c"],
        lines_of_business=["eo", "eo", "eo"],
    )
    retriever = VectorRetriever(
        index_root, manifest, embedding_client=_FakeEmbeddingClient(query_vec)
    )
    results = retriever.retrieve("query", MetadataFilters(), top_k=1)

    assert len(results) == 1
    assert results[0].document_id == "doc_b"


def test_vector_retrieve_missing_index_raises(tmp_path: Path):
    manifest = ManifestData(documents=[], by_id={}, raw={})
    with pytest.raises(FileNotFoundError):
        VectorRetriever(
            tmp_path / "missing",
            manifest,
            embedding_client=_FakeEmbeddingClient([0.0, 0.0, 0.0, 0.0]),
        )


def test_vector_retrieve_missing_doc_id_mapping_raises(tmp_path: Path):
    doc_ids = ["doc_a", "doc_b"]  # Only two mapped ids for a three-vector index.
    vectors = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ]
    query_vec = [0.0, 0.0, 1.0, 0.0]
    index_root = _build_index(tmp_path, vectors, doc_ids)
    manifest = _manifest(
        doc_ids,
        client_ids=["client_a", "client_b"],
        lines_of_business=["eo", "eo"],
    )
    retriever = VectorRetriever(
        index_root, manifest, embedding_client=_FakeEmbeddingClient(query_vec)
    )
    with pytest.raises(KeyError):
        retriever.retrieve("query", MetadataFilters(), top_k=10)

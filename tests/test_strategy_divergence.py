"""Deterministic fixture showing lexical (BM25) vs semantic (vector) divergence.

Document A uses the query's exact vocabulary ("E&O", "current").  Document B
uses synonymous vocabulary ("professional indemnity", "active", "claims history")
but refers to the same underlying concept.  BM25 (OR-joined tokens) should rank
A first; a mock semantic retriever that treats B as closer to the query should
rank B first.  This proves the harness can detect strategy-level differences.
"""
from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np
import pytest

from broker_retrieval_bench.indexing.manifest_loader import DocumentRecord, ManifestData
from broker_retrieval_bench.indexing.sqlite_index import build_index
from broker_retrieval_bench.retrieval.bm25 import BM25Retriever
from broker_retrieval_bench.retrieval.models import MetadataFilters
from broker_retrieval_bench.retrieval.vector_retriever import VectorRetriever


class _FakeEmbeddingClient:
    """Returns a deterministic query vector that is closer to doc_b than doc_a."""

    def __init__(self, vector: list[float]):
        self._vector = vector

    async def embed_query(self, query: str) -> list[float]:
        return self._vector

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._vector for _ in texts]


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
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "drive").mkdir(parents=True)

    # Doc A matches the canonical query vocabulary.
    (workspace / "drive" / "doc_a.md").write_text("E&O policy current renewal")
    # Doc B uses synonyms for the same concept.
    (workspace / "drive" / "doc_b.md").write_text(
        "professional indemnity active renewal claims history"
    )

    docs_info = [
        {
            "document_id": "doc_a",
            "source_system": "drive",
            "path": "drive/doc_a.md",
            "format": "md",
            "document_type": "policy",
            "client_id": "client_x",
            "line_of_business": "professional_liability",
        },
        {
            "document_id": "doc_b",
            "source_system": "drive",
            "path": "drive/doc_b.md",
            "format": "md",
            "document_type": "policy",
            "client_id": "client_x",
            "line_of_business": "professional_liability",
        },
    ]
    manifest = _manifest(docs_info)

    index_root = tmp_path / "indexes"
    sqlite_path = index_root / "sqlite" / "broker_workspace.db"
    build_index(manifest, sqlite_path, workspace)

    # Query vector aligns with doc_b; doc_a is orthogonal.
    query_vec = [1.0, 0.0, 0.0, 0.0]
    doc_a_vec = [0.0, 1.0, 0.0, 0.0]
    doc_b_vec = [0.99, 0.01, 0.0, 0.0]
    _build_faiss(
        index_root / "faiss",
        [doc_a_vec, doc_b_vec],
        ["doc_a", "doc_b"],
    )

    return index_root, manifest, query_vec


def test_bm25_prefers_exact_vocabulary(tmp_path: Path):
    index_root, manifest, _ = _setup(tmp_path)
    retriever = BM25Retriever(index_root / "sqlite" / "broker_workspace.db", manifest)
    results = retriever.retrieve("E&O current", MetadataFilters(), top_k=10)
    ids = [r.document_id for r in results]
    assert ids[0] == "doc_a"


def test_vector_prefers_synonym_semantics(tmp_path: Path):
    index_root, manifest, query_vec = _setup(tmp_path)
    retriever = VectorRetriever(
        index_root / "faiss",
        manifest,
        embedding_client=_FakeEmbeddingClient(query_vec),
    )
    results = retriever.retrieve("E&O current", MetadataFilters(), top_k=10)
    ids = [r.document_id for r in results]
    assert ids[0] == "doc_b"

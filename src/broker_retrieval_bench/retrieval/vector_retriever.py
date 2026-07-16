"""Vector retriever backed by a FAISS index and an async embedding client."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import faiss
import numpy as np

from broker_retrieval_bench.indexing.manifest_loader import ManifestData
from broker_retrieval_bench.retrieval.embedding_client import EmbeddingClient
from broker_retrieval_bench.retrieval.embedding_config import EmbeddingConfig
from broker_retrieval_bench.retrieval.models import MetadataFilters, RetrievedDocument


def _default_client() -> EmbeddingClient:
    """Return an embedding client configured from environment variables."""
    return EmbeddingClient(EmbeddingConfig.from_env())


class VectorRetriever:
    """Retrieve documents using dense vector similarity over a FAISS index.

    ``retrieve`` is synchronous because the CLI and evaluation runner invoke it
    from a synchronous context. Embedding is asynchronous, so this class bridges
    the two with ``asyncio.run(self._client.embed_query(query))``. This is only
    safe when no event loop is already running in the calling thread.
    """

    strategy: str = "vector"

    def __init__(
        self,
        index_root: Path,
        manifest: ManifestData,
        *,
        embedding_client: EmbeddingClient | None = None,
    ):
        self.index_root = Path(index_root)
        self.manifest = manifest
        self.faiss_path = self.index_root / "documents.faiss"
        self.doc_ids_path = self.index_root / "document_ids.json"
        self.metadata_path = self.index_root / "metadata.json"

        if not self.faiss_path.exists():
            raise FileNotFoundError(f"FAISS index not found: {self.faiss_path}")

        self._index = faiss.read_index(str(self.faiss_path))
        self._doc_ids = json.loads(self.doc_ids_path.read_text())
        self._meta = json.loads(self.metadata_path.read_text())
        self._client = embedding_client or _default_client()

    def retrieve(
        self,
        query: str,
        filters: MetadataFilters,
        top_k: int,
    ) -> list[RetrievedDocument]:
        """Return the top-k documents by cosine similarity to the query.

        Candidate documents are first restricted by the metadata filters, then
        ranked by FAISS inner-product search over L2-normalized vectors.
        """
        candidate_ids = self._candidate_ids(filters)
        if not candidate_ids:
            return []

        query_vec = asyncio.run(self._client.embed_query(query))
        dim = self._meta["dimensions"]
        query_array = np.array([query_vec], dtype="float32")
        if query_array.shape[1] != dim:
            raise ValueError(
                f"Query embedding dimension {query_array.shape[1]} does not match "
                f"index dimension {dim}"
            )

        ntotal = self._index.ntotal
        distances, indices = self._index.search(query_array, ntotal)

        candidate_set = set(candidate_ids)
        scored: list[tuple[int, float, str]] = []
        for row_idx, score in zip(indices[0], distances[0]):
            if row_idx < 0 or row_idx >= len(self._doc_ids):
                raise KeyError(
                    f"FAISS row index {row_idx} has no document_id mapping "
                    f"(index has {len(self._doc_ids)} mapped rows)"
                )
            doc_id = self._doc_ids[row_idx]
            if doc_id not in candidate_set:
                continue
            scored.append((row_idx, float(score), doc_id))

        scored.sort(key=lambda item: item[1], reverse=True)

        results: list[RetrievedDocument] = []
        for rank, (row_idx, score, doc_id) in enumerate(scored[:top_k], start=1):
            doc = self.manifest.by_id[doc_id]
            results.append(
                RetrievedDocument(
                    document_id=doc_id,
                    rank=rank,
                    score=score,
                    path=doc.path,
                    source_system=doc.source_system,
                    document_type=doc.document_type,
                    line_of_business=doc.line_of_business,
                    is_current_version=doc.is_current_version,
                    noise_tags=list(doc.noise_tags),
                    vector_rank=rank,
                    vector_score=score,
                )
            )

        return results

    def _candidate_ids(self, filters: MetadataFilters) -> list[str]:
        """Return document ids from the manifest that match the metadata filters."""
        ids: list[str] = []
        for doc_id, doc in self.manifest.by_id.items():
            if filters.client_id and doc.client_id != filters.client_id:
                continue
            if filters.account_id and doc.account_id != filters.account_id:
                continue
            if (
                filters.line_of_business
                and doc.line_of_business is not None
                and doc.line_of_business != filters.line_of_business
            ):
                continue
            ids.append(doc_id)
        return ids

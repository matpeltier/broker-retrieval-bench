"""Hybrid retriever that fuses BM25 and dense-vector rankings with RRF."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from broker_retrieval_bench import paths
from broker_retrieval_bench.indexing.manifest_loader import ManifestData
from broker_retrieval_bench.retrieval.bm25 import BM25Retriever
from broker_retrieval_bench.retrieval.embedding_config import EmbeddingConfig
from broker_retrieval_bench.retrieval.models import MetadataFilters, RetrievedDocument
from broker_retrieval_bench.retrieval.rrf import reciprocal_rank_fusion
from broker_retrieval_bench.retrieval.vector_retriever import VectorRetriever


class HybridRetriever:
    """Retrieve documents by combining BM25 and vector rankings.

    The retriever delegates candidate generation to a ``BM25Retriever`` (over a
    SQLite FTS5 index) and a ``VectorRetriever`` (over a FAISS index). Each
    sub-retriever is asked for a configurable number of candidates taken from
    ``EmbeddingConfig``. The two rankings are fused with
    ``reciprocal_rank_fusion`` using ``config.hybrid_rrf_k``.

    The fused ``RetrievedDocument`` objects preserve per-strategy rank and score
    metadata when a document was returned by that strategy, preferring the BM25
    result for base fields such as ``path`` and ``source_system`` when a
    document appears in both rankings.
    """

    strategy: str = "hybrid"

    def __init__(
        self,
        index_root: Path,
        manifest: ManifestData,
        *,
        embedding_client: Any | None = None,
        config: EmbeddingConfig | None = None,
    ):
        self.index_root = Path(index_root)
        sqlite_path = self.index_root / Path(paths.SQLITE_INDEX_PATH).relative_to(
            paths.INDEXES_DIR
        )
        faiss_dir = self.index_root / Path(paths.FAISS_INDEX_DIR).relative_to(
            paths.INDEXES_DIR
        )

        if not sqlite_path.exists():
            raise FileNotFoundError(f"SQLite index missing for hybrid: {sqlite_path}")
        if not faiss_dir.exists():
            raise FileNotFoundError(f"FAISS index missing for hybrid: {faiss_dir}")

        self._bm25 = BM25Retriever(sqlite_path, manifest)
        self._vector = VectorRetriever(
            faiss_dir, manifest, embedding_client=embedding_client
        )
        self._config = config

    def retrieve(
        self, query: str, filters: MetadataFilters, top_k: int
    ) -> list[RetrievedDocument]:
        """Return the top-k documents by fused BM25 + vector ranking."""
        if self._config is None:
            self._config = EmbeddingConfig.from_env()

        bm25_results = self._bm25.retrieve(
            query, filters, self._config.hybrid_bm25_candidates
        )
        vec_results = self._vector.retrieve(
            query, filters, self._config.hybrid_vector_candidates
        )

        rankings = {
            "bm25": [r.document_id for r in bm25_results],
            "vector": [r.document_id for r in vec_results],
        }
        fused = reciprocal_rank_fusion(rankings, k=self._config.hybrid_rrf_k)

        bm25_by_id = {r.document_id: r for r in bm25_results}
        vec_by_id = {r.document_id: r for r in vec_results}

        fused_docs: list[RetrievedDocument] = []
        for rank, (doc_id, score) in enumerate(fused, start=1):
            bm25_doc = bm25_by_id.get(doc_id)
            vec_doc = vec_by_id.get(doc_id)
            base = bm25_doc if bm25_doc is not None else vec_doc
            if base is None:
                continue

            updates: dict[str, Any] = {
                "rank": rank,
                "score": score,
                "hybrid_score": score,
            }
            if bm25_doc is not None:
                updates["bm25_rank"] = bm25_doc.bm25_rank
                updates["bm25_score"] = bm25_doc.bm25_score
            else:
                updates["bm25_rank"] = None
                updates["bm25_score"] = None

            if vec_doc is not None:
                updates["vector_rank"] = vec_doc.vector_rank
                updates["vector_score"] = vec_doc.vector_score
            else:
                updates["vector_rank"] = None
                updates["vector_score"] = None

            fused_docs.append(base.model_copy(update=updates))

        return fused_docs[:top_k]

"""Retriever protocol and strategy registry."""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Protocol

from broker_retrieval_bench.indexing.manifest_loader import ManifestData
from broker_retrieval_bench.retrieval.bm25 import BM25Retriever
from broker_retrieval_bench.retrieval.embedding_client import EmbeddingClient
from broker_retrieval_bench.retrieval.hybrid_retriever import HybridRetriever
from broker_retrieval_bench.retrieval.models import MetadataFilters, RetrievedDocument
from broker_retrieval_bench.retrieval.vector_retriever import VectorRetriever


class Retriever(Protocol):
    strategy: str

    def retrieve(self, query: str, filters: MetadataFilters, top_k: int) -> list[RetrievedDocument]:
        ...


STRATEGIES: dict[str, Callable[[Path, ManifestData, EmbeddingClient | None], Retriever]] = {
    "bm25": lambda index_path, manifest, _: BM25Retriever(index_path, manifest),
    "vector": lambda index_path, manifest, embedding_client: VectorRetriever(
        index_path, manifest, embedding_client=embedding_client
    ),
    "hybrid": lambda index_path, manifest, embedding_client: HybridRetriever(
        index_path, manifest, embedding_client=embedding_client
    ),
}


def get_retriever(
    strategy: str,
    index_path: Path,
    manifest: ManifestData,
    embedding_client: EmbeddingClient | None = None,
) -> Retriever:
    """Return a retriever for the requested strategy.

    Args:
        strategy: Name of the retrieval strategy.
        index_path: Path to the SQLite index file (for bm25).
        manifest: Loaded workspace manifest.
        embedding_client: Optional embedding client for vector/hybrid strategies.

    Raises:
        ValueError: If the strategy is not registered.
    """
    if strategy not in STRATEGIES:
        raise ValueError(
            f"Unknown retrieval strategy: {strategy!r}. "
            f"Available: {list(STRATEGIES.keys())}"
        )
    return STRATEGIES[strategy](index_path, manifest, embedding_client)

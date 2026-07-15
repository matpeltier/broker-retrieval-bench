from __future__ import annotations

from pathlib import Path

import pytest

from broker_retrieval_bench.indexing.manifest_loader import ManifestData
from broker_retrieval_bench.retrieval.base import STRATEGIES, get_retriever
from broker_retrieval_bench.retrieval.bm25 import BM25Retriever


def test_get_retriever_bm25(tmp_path):
    manifest = ManifestData(documents=[], by_id={}, raw={})
    # BM25Retriever validates that the SQLite file exists; create a placeholder.
    index_path = tmp_path / "index.db"
    index_path.touch()
    retriever = get_retriever("bm25", index_path, manifest)
    assert isinstance(retriever, BM25Retriever)
    assert retriever.strategy == "bm25"


def test_get_retriever_unknown(tmp_path):
    manifest = ManifestData(documents=[], by_id={}, raw={})
    with pytest.raises(ValueError) as exc:
        get_retriever("gte", tmp_path / "index.db", manifest)
    assert "gte" in str(exc.value)


def test_strategies_registered():
    assert set(STRATEGIES.keys()) == {"bm25", "vector", "hybrid"}

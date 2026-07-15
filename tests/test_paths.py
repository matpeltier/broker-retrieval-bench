from __future__ import annotations

from broker_retrieval_bench import paths


def test_retrieval_paths_exist():
    assert paths.INDEXES_DIR == "indexes"
    assert paths.SQLITE_INDEX_DIR == "indexes/sqlite"
    assert paths.SQLITE_INDEX_PATH == "indexes/sqlite/broker_workspace.db"
    assert paths.RUNS_DIR == "runs"
    assert paths.RETRIEVAL_RUNS_DIR == "runs/retrieval"


def test_faiss_index_dir():
    assert paths.FAISS_INDEX_DIR == "indexes/faiss"


def test_retrieval_comparisons_dir():
    assert paths.RETRIEVAL_COMPARISONS_DIR == "runs/retrieval_comparisons"

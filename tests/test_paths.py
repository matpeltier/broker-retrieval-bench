from __future__ import annotations

from broker_retrieval_bench import paths


def test_retrieval_paths_exist():
    assert paths.INDEXES_DIR == "indexes"
    assert paths.SQLITE_INDEX_DIR == "indexes/sqlite"
    assert paths.SQLITE_INDEX_PATH == "indexes/sqlite/broker_workspace.db"
    assert paths.RUNS_DIR == "runs"
    assert paths.RETRIEVAL_RUNS_DIR == "runs/retrieval"

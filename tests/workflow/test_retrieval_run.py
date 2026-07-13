import json
from pathlib import Path

import pytest

from broker_retrieval_bench.workflow.models import RetrievedDoc, RetrievalRunRecord
from broker_retrieval_bench.workflow.retrieval_run import RetrievalRunError, load_retrieval_run


def _write_jsonl(path: Path, records: list[dict]) -> None:
    """Write records as one JSON object per line."""
    with path.open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record) + "\n")


def _valid_record(task_id: str = "t1") -> dict:
    return {
        "task_id": task_id,
        "task_family": "policy_renewal",
        "line_of_business": "commercial_auto",
        "query": "Find the renewal",
        "top_k": 3,
        "retrieved_documents": [
            {
                "rank": 1,
                "document_id": "d1",
                "score": 0.9,
                "label": "required",
                "path": "docs/d1.md",
                "source_system": "drive",
                "document_type": "policy",
                "is_current_version": True,
            }
        ],
    }


def test_load_retrieval_run_from_file(tmp_path: Path) -> None:
    results_path = tmp_path / "results.jsonl"
    _write_jsonl(results_path, [_valid_record("t1"), _valid_record("t2")])

    records = load_retrieval_run(results_path)

    assert len(records) == 2
    assert all(isinstance(r, RetrievalRunRecord) for r in records)
    assert records[0].task_id == "t1"
    assert records[1].task_id == "t2"
    assert len(records[0].retrieved_documents) == 1
    assert isinstance(records[0].retrieved_documents[0], RetrievedDoc)


def test_load_retrieval_run_from_directory(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_2026"
    run_dir.mkdir()
    results_path = run_dir / "results.jsonl"
    _write_jsonl(results_path, [_valid_record("t1")])

    records = load_retrieval_run(run_dir)

    assert len(records) == 1
    assert records[0].task_id == "t1"


def test_load_retrieval_run_skips_blank_lines(tmp_path: Path) -> None:
    results_path = tmp_path / "results.jsonl"
    with results_path.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps(_valid_record("t1")) + "\n")
        fh.write("\n")
        fh.write("   \n")
        fh.write(json.dumps(_valid_record("t2")) + "\n")

    records = load_retrieval_run(results_path)

    assert len(records) == 2
    assert records[0].task_id == "t1"
    assert records[1].task_id == "t2"


def test_load_retrieval_run_malformed_json_raises(tmp_path: Path) -> None:
    results_path = tmp_path / "results.jsonl"
    with results_path.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps(_valid_record("t1")) + "\n")
        fh.write("this is not json\n")

    with pytest.raises(RetrievalRunError) as exc:
        load_retrieval_run(results_path)
    assert "malformed JSON on line 2" in str(exc.value)


def test_load_retrieval_run_missing_file_raises(tmp_path: Path) -> None:
    missing_path = tmp_path / "does_not_exist.jsonl"

    with pytest.raises(RetrievalRunError) as exc:
        load_retrieval_run(missing_path)
    assert "not found" in str(exc.value)


def test_load_retrieval_run_missing_directory_raises(tmp_path: Path) -> None:
    missing_dir = tmp_path / "missing_run"

    with pytest.raises(RetrievalRunError) as exc:
        load_retrieval_run(missing_dir)
    assert "not found" in str(exc.value)


def test_load_retrieval_run_empty_file_raises(tmp_path: Path) -> None:
    results_path = tmp_path / "results.jsonl"
    results_path.write_text("\n\n", encoding="utf-8")

    with pytest.raises(RetrievalRunError) as exc:
        load_retrieval_run(results_path)
    assert "empty retrieval run" in str(exc.value)


def test_load_retrieval_run_schema_validation_missing_task_id(tmp_path: Path) -> None:
    results_path = tmp_path / "results.jsonl"
    record = _valid_record("t1")
    del record["task_id"]
    _write_jsonl(results_path, [record])

    with pytest.raises(RetrievalRunError) as exc:
        load_retrieval_run(results_path)
    assert "schema validation failed on line 1" in str(exc.value)

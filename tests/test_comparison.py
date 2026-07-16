"""Tests for the retrieval run comparison module."""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from broker_retrieval_bench.retrieval.comparison import ComparisonError, _METRIC_FIELDS, compare_runs, load_run
from broker_retrieval_bench.retrieval.metrics import aggregate
from broker_retrieval_bench.retrieval.models import RetrievedDocument, RunMetrics, TaskMetrics, TaskResult


def _doc(
    document_id: str,
    rank: int,
    label: str | None = None,
    path: str = "synthetic_workspace/drive/doc.md",
    source_system: str = "drive",
    document_type: str = "policy",
) -> RetrievedDocument:
    return RetrievedDocument(
        document_id=document_id,
        rank=rank,
        score=1.0 / rank,
        path=path,
        source_system=source_system,
        document_type=document_type,
        label=label,
    )


def _make_task_result(
    task_id: str,
    retrieved: list[RetrievedDocument],
    recall_at_10: float,
    forbidden: bool = False,
    wrong_version: bool = False,
    wrong_version_at_1: bool = False,
    stale_in_top_10: int = 0,
    noise: float = 0.0,
    family: str = "submission_context_assembly",
    lob: str = "professional_liability",
) -> TaskResult:
    return TaskResult(
        task_id=task_id,
        task_family=family,
        line_of_business=lob,
        query="query",
        top_k=10,
        retrieved_documents=retrieved,
        metrics=TaskMetrics(
            recall_at_5=recall_at_10,
            recall_at_10=recall_at_10,
            mrr_at_10=recall_at_10,
            ndcg_at_10=recall_at_10,
            has_forbidden_at_10=forbidden,
            has_wrong_version_at_10=wrong_version,
            has_wrong_version_at_1=wrong_version_at_1,
            has_wrong_version_at_3=wrong_version,
            has_wrong_version_at_5=wrong_version,
            stale_documents_in_top_10=stale_in_top_10,
            noise_at_10=noise,
        ),
    )


def _write_run(
    tmp_path: Path,
    strategy: str,
    results: list[TaskResult],
    name: str | None = None,
) -> Path:
    run_dir = tmp_path / "runs" / "retrieval" / (name or strategy)
    run_dir.mkdir(parents=True)
    config = {
        "strategy": strategy,
        "top_k": 10,
        "timestamp": "2026-01-01T00:00:00+00:00",
        "index_path": str(tmp_path / "indexes"),
        "manifest_path": str(tmp_path / "manifest.yaml"),
        "gold_path": str(tmp_path / "gold.yaml"),
    }
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")

    metrics_path = run_dir / "metrics.json"
    metrics_path.write_text(aggregate(results).model_dump_json(indent=2), encoding="utf-8")

    results_path = run_dir / "results.jsonl"
    with results_path.open("w", encoding="utf-8") as fh:
        for result in results:
            fh.write(result.model_dump_json() + "\n")

    return run_dir


def _fixture_runs(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Create bm25, vector, and hybrid runs with known relative performance."""
    bm25_task1 = _make_task_result(
        "task_1",
        [_doc("doc_req1", 1, "required")],
        recall_at_10=0.5,
    )
    bm25_task2 = _make_task_result(
        "task_2",
        [_doc("doc_req3", 1, "required")],
        recall_at_10=1.0,
    )
    bm25_dir = _write_run(tmp_path, "bm25", [bm25_task1, bm25_task2], name="bm25")

    vector_task1 = _make_task_result(
        "task_1",
        [
            _doc("doc_req1", 1, "required"),
            _doc("doc_req2", 2, "required"),
            _doc("doc_forbidden", 3, "forbidden"),
        ],
        recall_at_10=1.0,
        forbidden=True,
        noise=1.0 / 3.0,
    )
    vector_task2 = _make_task_result(
        "task_2",
        [_doc("doc_req3", 1, "required")],
        recall_at_10=1.0,
    )
    vector_dir = _write_run(tmp_path, "vector", [vector_task1, vector_task2], name="vector")

    hybrid_task1 = _make_task_result(
        "task_1",
        [
            _doc("doc_req1", 1, "required"),
            _doc("doc_req2", 2, "required"),
        ],
        recall_at_10=1.0,
    )
    hybrid_task2 = _make_task_result(
        "task_2",
        [_doc("doc_distractor", 1, "distractor")],
        recall_at_10=0.0,
        noise=1.0,
    )
    hybrid_dir = _write_run(tmp_path, "hybrid", [hybrid_task1, hybrid_task2], name="hybrid")

    return bm25_dir, vector_dir, hybrid_dir


def test_compare_runs_writes_three_artifacts(tmp_path: Path) -> None:
    bm25_dir, vector_dir, _ = _fixture_runs(tmp_path)
    dest = compare_runs([bm25_dir, vector_dir], tmp_path / "comparison_output")
    assert (dest / "comparison.json").exists()
    assert (dest / "comparison.md").exists()
    assert (dest / "task_deltas.csv").exists()


def test_compare_runs_metric_table_includes_all_strategies(tmp_path: Path) -> None:
    bm25_dir, vector_dir, hybrid_dir = _fixture_runs(tmp_path)
    dest = compare_runs([bm25_dir, vector_dir, hybrid_dir], tmp_path / "comparison_output")
    data = __import__("json").loads((dest / "comparison.json").read_text())
    assert set(data["metric_table"].keys()) == {"bm25", "vector", "hybrid"}


def test_compare_runs_deltas_vs_bm25_baseline(tmp_path: Path) -> None:
    bm25_dir, vector_dir, hybrid_dir = _fixture_runs(tmp_path)
    dest = compare_runs([bm25_dir, vector_dir, hybrid_dir], tmp_path / "comparison_output")
    data = __import__("json").loads((dest / "comparison.json").read_text())
    assert "bm25" not in data["deltas"]
    assert "vector" in data["deltas"]
    assert "hybrid" in data["deltas"]
    assert "recall_at_10" in data["deltas"]["vector"]


def test_compare_runs_improved_degraded_tasks(tmp_path: Path) -> None:
    bm25_dir, _, hybrid_dir = _fixture_runs(tmp_path)
    dest = compare_runs([bm25_dir, hybrid_dir], tmp_path / "comparison_output")
    data = __import__("json").loads((dest / "comparison.json").read_text())
    hybrid_deltas = data["per_task_deltas"]["hybrid"]
    improved_ids = {e["task_id"] for e in hybrid_deltas["improved"]}
    degraded_ids = {e["task_id"] for e in hybrid_deltas["degraded"]}
    assert "task_1" in improved_ids
    assert "task_2" in degraded_ids


def test_compare_runs_vector_found_required_bm25_missed(tmp_path: Path) -> None:
    bm25_dir, vector_dir, _ = _fixture_runs(tmp_path)
    dest = compare_runs([bm25_dir, vector_dir], tmp_path / "comparison_output")
    data = __import__("json").loads((dest / "comparison.json").read_text())
    items = data["vector_found_required_bm25_missed"]
    assert any(item["task_id"] == "task_1" and item["doc_id"] == "doc_req2" for item in items)


def test_compare_runs_missing_run_dir_raises(tmp_path: Path) -> None:
    bm25_dir, _, _ = _fixture_runs(tmp_path)
    with pytest.raises(ComparisonError):
        compare_runs([bm25_dir, tmp_path / "does_not_exist"], tmp_path / "out")


def test_compare_runs_missing_metrics_raises(tmp_path: Path) -> None:
    run_dir = tmp_path / "incomplete"
    run_dir.mkdir()
    (run_dir / "config.yaml").write_text(yaml.safe_dump({"strategy": "bm25"}), encoding="utf-8")
    (run_dir / "results.jsonl").write_text("", encoding="utf-8")
    with pytest.raises(ComparisonError):
        load_run(run_dir)


def test_compare_runs_unidentifiable_strategy_raises(tmp_path: Path) -> None:
    run_dir = _write_run(tmp_path, "bm25", [], name="no_strategy")
    (run_dir / "config.yaml").write_text(yaml.safe_dump({"top_k": 10}), encoding="utf-8")
    with pytest.raises(ComparisonError):
        load_run(run_dir)


def test_compare_runs_report_includes_family_and_lob_breakdown(tmp_path: Path) -> None:
    """Regression: comparison report must surface breakdown by all 4 families and by LOB."""
    families = [
        "submission_context_assembly",
        "missing_document_check",
        "current_version_retrieval",
        "entity_disambiguation",
    ]
    lobs = ["professional_liability", "general_liability"]
    bm25_results: list[TaskResult] = []
    hybrid_results: list[TaskResult] = []
    for i, (family, lob) in enumerate(zip(families, lobs * 2)):
        doc = _doc(f"doc_{family}", 1, "required")
        bm25_results.append(_make_task_result(f"task_{i}", [doc], 1.0, family=family, lob=lob))
        hybrid_results.append(_make_task_result(f"task_{i}", [doc], 1.0, family=family, lob=lob))

    bm25_dir = _write_run(tmp_path, "bm25", bm25_results, name="bm25_breakdown")
    hybrid_dir = _write_run(tmp_path, "hybrid", hybrid_results, name="hybrid_breakdown")

    dest = compare_runs([bm25_dir, hybrid_dir], tmp_path / "comparison_output")
    data = __import__("json").loads((dest / "comparison.json").read_text())
    md = (dest / "comparison.md").read_text()

    for family in families:
        assert family in data["by_family"]["bm25"], family
        assert family in data["by_family"]["hybrid"], family
        assert f"## Family Breakdown" in md
        assert family in md

    for lob in lobs:
        assert lob in data["by_line_of_business"]["bm25"], lob
        assert lob in data["by_line_of_business"]["hybrid"], lob
        assert f"## Line of Business Breakdown" in md
        assert lob in md


def test_metric_fields_include_tiered_wrong_version_rates() -> None:
    expected = [
        "recall_at_5",
        "recall_at_10",
        "mrr_at_10",
        "ndcg_at_10",
        "forbidden_at_10_rate",
        "wrong_version_at_10_rate",
        "wrong_version_at_1_rate",
        "wrong_version_at_3_rate",
        "wrong_version_at_5_rate",
        "average_stale_documents_in_top_10",
        "noise_at_10_rate",
        "wrong_entity_at_10_rate",
        "wrong_entity_at_1_rate",
        "wrong_entity_at_3_rate",
        "wrong_entity_at_5_rate",
        "average_wrong_entity_documents_in_top_10",
    ]
    assert _METRIC_FIELDS == expected


def test_metric_fields_include_wrong_entity_rates() -> None:
    assert "wrong_entity_at_10_rate" in _METRIC_FIELDS
    assert "wrong_entity_at_1_rate" in _METRIC_FIELDS


def test_compare_runs_csv_has_extended_columns(tmp_path: Path) -> None:
    bm25_dir, vector_dir, _ = _fixture_runs(tmp_path)
    dest = compare_runs([bm25_dir, vector_dir], tmp_path / "comparison_output")
    csv_text = (dest / "task_deltas.csv").read_text()
    header = csv_text.splitlines()[0]
    assert header == (
        "task_id,family,strategy,baseline_recall_at_10,strategy_recall_at_10,"
        "delta,baseline_wrong_version_at_1,strategy_wrong_version_at_1,"
        "baseline_stale_in_top_10,strategy_stale_in_top_10,"
        "baseline_wrong_entity_at_1,strategy_wrong_entity_at_1,"
        "baseline_wrong_entity_in_top_10,strategy_wrong_entity_in_top_10"
    )


def test_compare_runs_csv_has_wrong_entity_columns(tmp_path: Path) -> None:
    bm25_dir, vector_dir, _ = _fixture_runs(tmp_path)
    dest = compare_runs([bm25_dir, vector_dir], tmp_path / "comparison_output")
    csv_text = (dest / "task_deltas.csv").read_text()
    header = csv_text.splitlines()[0]
    assert "baseline_wrong_entity_at_1" in header
    assert "strategy_wrong_entity_at_1" in header
    assert "baseline_wrong_entity_in_top_10" in header
    assert "strategy_wrong_entity_in_top_10" in header


def test_compare_runs_md_contains_stale_at_rank_1_section(tmp_path: Path) -> None:
    bm25_dir, vector_dir, hybrid_dir = _fixture_runs(tmp_path)
    dest = compare_runs([bm25_dir, vector_dir, hybrid_dir], tmp_path / "comparison_output")
    md = (dest / "comparison.md").read_text()
    assert "## Stale-Version-At-Rank-1 vs Stale-Elsewhere" in md
    for strategy in ("vector", "hybrid"):
        assert f"### {strategy}" in md
        assert "**Stale at rank 1" in md
        assert "**Stale elsewhere in top-10" in md


def test_compare_runs_md_contains_wrong_entity_section(tmp_path: Path) -> None:
    bm25_dir, vector_dir, hybrid_dir = _fixture_runs(tmp_path)
    dest = compare_runs([bm25_dir, vector_dir, hybrid_dir], tmp_path / "comparison_output")
    md = (dest / "comparison.md").read_text()
    assert "## Wrong-Entity-At-Rank-1 vs Wrong-Entity-Elsewhere" in md
    for strategy in ("vector", "hybrid"):
        assert f"### {strategy}" in md
        assert "**Wrong entity at rank 1" in md
        assert "**Wrong entity elsewhere in top-10" in md

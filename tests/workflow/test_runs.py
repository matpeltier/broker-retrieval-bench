from datetime import datetime, timezone
from pathlib import Path

import pytest

from broker_retrieval_bench.workflow.config import WorkflowConfig
from broker_retrieval_bench.workflow.models import (
    SCORE_DIMENSIONS,
    ContextDocument,
    ContextLimits,
    ContextPackage,
    JudgeSuggestion,
)
from broker_retrieval_bench.workflow.runs import (
    RUN_SUBDIRS,
    WorkflowRunError,
    create_workflow_run_dir,
    iter_context_packages,
    iter_judge_suggestions,
    read_judge_suggestion,
    read_raw_output,
    read_run_config,
    write_context_package,
    write_judge_suggestion,
    write_metadata,
    write_raw_output,
    write_run_config,
)


def _make_config() -> WorkflowConfig:
    return WorkflowConfig.from_env(
        {
            "OPENROUTER_API_KEY": "secret-key",
            "BROKER_EVAL_MODEL": "test/eval",
            "BROKER_JUDGE_MODEL": "test/judge",
            "WORKFLOW_GEN_CONCURRENCY": "2",
            "WORKFLOW_MAX_CONTEXT_CHARS": "10000",
            "WORKFLOW_MAX_TASKS": "5",
            "WORKFLOW_TOP_K": "8",
        }
    )


def _make_package(task_id: str = "task_1") -> ContextPackage:
    return ContextPackage(
        task_id=task_id,
        user_query="Query",
        task_family="submission_context_assembly",
        line_of_business="professional_liability",
        documents=[
            ContextDocument(
                document_id="d1",
                rank=1,
                retrieval_score=1.0,
                source_system="drive",
                document_type="policy",
                path="a.md",
                is_current_version=True,
                text="text",
            )
        ],
        context_limits=ContextLimits(
            max_chars=10000,
            truncated=False,
            included_documents=1,
            dropped_documents=0,
        ),
    )


def test_create_workflow_run_dir_creates_subdirs(tmp_path: Path) -> None:
    run_dir = create_workflow_run_dir(tmp_path / "runs")

    assert run_dir.exists()
    assert run_dir.parent.name == "runs"
    for subdir in RUN_SUBDIRS:
        assert (run_dir / subdir).is_dir()


def test_create_workflow_run_dir_avoids_collision(tmp_path: Path) -> None:
    base = tmp_path / "runs"
    first = create_workflow_run_dir(base)
    second = create_workflow_run_dir(base)

    assert first != second
    assert second.name.startswith(first.name)


def test_write_run_config_round_trip_excludes_api_key(tmp_path: Path) -> None:
    config = _make_config()
    run_dir = create_workflow_run_dir(tmp_path / "runs")

    write_run_config(
        run_dir,
        config,
        retrieval_run_path="runs/retrieval/20260101T000000",
        workspace_dir="synthetic_workspace",
        top_k=8,
        created_at="2026-01-01T00:00:00+00:00",
    )

    raw_text = (run_dir / "config.yaml").read_text(encoding="utf-8")
    assert "secret-key" not in raw_text
    assert "OPENROUTER_API_KEY" not in raw_text

    loaded = read_run_config(run_dir)
    assert loaded["eval_model"] == "test/eval"
    assert loaded["judge_model"] == "test/judge"
    assert loaded["gen_concurrency"] == 2
    assert loaded["max_context_chars"] == 10000
    assert loaded["max_tasks"] == 5
    assert loaded["top_k"] == 8
    assert loaded["retrieval_run_path"] == "runs/retrieval/20260101T000000"
    assert loaded["workspace_dir"] == "synthetic_workspace"
    assert loaded["created_at"] == "2026-01-01T00:00:00+00:00"


def test_read_run_config_missing_raises(tmp_path: Path) -> None:
    with pytest.raises(WorkflowRunError):
        read_run_config(tmp_path / "nonexistent")


def test_write_and_iter_context_packages(tmp_path: Path) -> None:
    run_dir = create_workflow_run_dir(tmp_path / "runs")
    package = _make_package("task_a")

    write_context_package(run_dir, package)
    packages = list(iter_context_packages(run_dir))

    assert len(packages) == 1
    assert packages[0].task_id == "task_a"


def test_iter_context_packages_sorted_by_task_id(tmp_path: Path) -> None:
    run_dir = create_workflow_run_dir(tmp_path / "runs")
    for task_id in ("task_z", "task_a", "task_m"):
        write_context_package(run_dir, _make_package(task_id))

    packages = list(iter_context_packages(run_dir))
    assert [p.task_id for p in packages] == ["task_a", "task_m", "task_z"]


def test_iter_context_packages_missing_dir_raises(tmp_path: Path) -> None:
    run_dir = create_workflow_run_dir(tmp_path / "runs")
    with pytest.raises(WorkflowRunError):
        list(iter_context_packages(tmp_path / "other"))


def test_iter_context_packages_empty_dir_raises(tmp_path: Path) -> None:
    run_dir = create_workflow_run_dir(tmp_path / "runs")
    with pytest.raises(WorkflowRunError):
        list(iter_context_packages(run_dir))


def test_write_and_read_raw_output(tmp_path: Path) -> None:
    run_dir = create_workflow_run_dir(tmp_path / "runs")
    write_raw_output(run_dir, "task_a", "# Output")

    assert read_raw_output(run_dir, "task_a") == "# Output"


def test_read_raw_output_missing_raises(tmp_path: Path) -> None:
    run_dir = create_workflow_run_dir(tmp_path / "runs")
    with pytest.raises(WorkflowRunError):
        read_raw_output(run_dir, "missing")


def test_write_metadata_creates_json(tmp_path: Path) -> None:
    import json

    run_dir = create_workflow_run_dir(tmp_path / "runs")
    write_metadata(run_dir, "task_a", {"score": 4})

    path = run_dir / "metadata" / "task_a.json"
    assert path.exists()
    assert json.loads(path.read_text(encoding="utf-8")) == {"score": 4}


def test_write_judge_suggestion_round_trip(tmp_path: Path) -> None:
    run_dir = create_workflow_run_dir(tmp_path / "runs")
    suggestion = JudgeSuggestion(
        task_id="task_a",
        suggested_scores={dim: 3 for dim in SCORE_DIMENSIONS},
        critical_failure=False,
        critical_failure_reason="",
        rationale="Looks reasonable.",
        review_required=True,
    )

    write_judge_suggestion(run_dir, suggestion)

    loaded = read_judge_suggestion(run_dir, "task_a")
    assert loaded.task_id == "task_a"
    assert loaded.suggested_scores["field_extraction"] == 3
    assert loaded.rationale == "Looks reasonable."


def test_iter_judge_suggestions_sorted_by_task_id(tmp_path: Path) -> None:
    run_dir = create_workflow_run_dir(tmp_path / "runs")
    for task_id in ("task_z", "task_a", "task_m"):
        suggestion = JudgeSuggestion(
            task_id=task_id,
            suggested_scores={dim: 3 for dim in SCORE_DIMENSIONS},
            critical_failure=False,
        )
        write_judge_suggestion(run_dir, suggestion)

    suggestions = list(iter_judge_suggestions(run_dir))
    assert [s.task_id for s in suggestions] == ["task_a", "task_m", "task_z"]


def test_iter_judge_suggestions_tolerates_missing_dir(tmp_path: Path) -> None:
    run_dir = create_workflow_run_dir(tmp_path / "runs")
    assert list(iter_judge_suggestions(run_dir)) == []


def test_read_judge_suggestion_missing_raises(tmp_path: Path) -> None:
    run_dir = create_workflow_run_dir(tmp_path / "runs")
    with pytest.raises(WorkflowRunError):
        read_judge_suggestion(run_dir, "missing")

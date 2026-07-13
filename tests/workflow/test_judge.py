import asyncio
from pathlib import Path

import pytest

from broker_retrieval_bench.workflow.judge import judge_workflow
from broker_retrieval_bench.workflow.models import (
    SCORE_DIMENSIONS,
    ContextDocument,
    ContextLimits,
    ContextPackage,
)
from broker_retrieval_bench.workflow.openrouter import WorkflowGenerationError
from broker_retrieval_bench.workflow.runs import (
    create_workflow_run_dir,
    read_judge_suggestion,
    write_context_package,
    write_raw_output,
)


def _make_package(task_id: str) -> ContextPackage:
    return ContextPackage(
        task_id=task_id,
        user_query=f"Query {task_id}",
        task_family="submission_context_assembly",
        line_of_business="professional_liability",
        documents=[
            ContextDocument(
                document_id=f"d_{task_id}",
                rank=1,
                retrieval_score=1.0,
                source_system="drive",
                document_type="policy",
                path=f"{task_id}.md",
                is_current_version=True,
                text=f"Text for {task_id}",
            )
        ],
        context_limits=ContextLimits(
            max_chars=60000,
            truncated=False,
            included_documents=1,
            dropped_documents=0,
        ),
    )


def _valid_suggestion_data() -> dict:
    return {
        "suggested_scores": {dim: 4 for dim in SCORE_DIMENSIONS},
        "critical_failure": False,
        "critical_failure_reason": "",
        "rationale": "Looks reasonable.",
        "review_required": True,
    }


class FakeJsonClient:
    """Test double returning canned JSON responses."""

    def __init__(self, response: dict):
        self._response = response
        self.calls: list[tuple[str, str | None]] = []

    async def call_json(
        self, prompt: str, *, model: str | None = None
    ) -> dict:
        self.calls.append((prompt, model))
        return self._response.copy()


def test_judge_workflow_writes_suggestions(tmp_path: Path) -> None:
    run_dir = create_workflow_run_dir(tmp_path / "runs")
    packages = [_make_package("task_a"), _make_package("task_b")]
    for package in packages:
        write_context_package(run_dir, package)
        write_raw_output(run_dir, package.task_id, f"Output for {package.task_id}")

    fake = FakeJsonClient(_valid_suggestion_data())

    task_ids = asyncio.run(
        judge_workflow(packages, client=fake, run_dir=run_dir, judge_model="judge-x")
    )

    assert task_ids == ["task_a", "task_b"]
    assert len(fake.calls) == 2
    assert all(call[1] == "judge-x" for call in fake.calls)

    for task_id in ("task_a", "task_b"):
        suggestion = read_judge_suggestion(run_dir, task_id)
        assert suggestion.task_id == task_id
        for dimension in SCORE_DIMENSIONS:
            assert suggestion.suggested_scores[dimension] == 4
        assert suggestion.critical_failure is False
        assert suggestion.review_required is True


def test_judge_workflow_prompt_includes_metadata_and_output(tmp_path: Path) -> None:
    run_dir = create_workflow_run_dir(tmp_path / "runs")
    package = _make_package("task_a")
    write_context_package(run_dir, package)
    write_raw_output(run_dir, "task_a", "## Raw output")

    fake = FakeJsonClient(_valid_suggestion_data())

    asyncio.run(
        judge_workflow([package], client=fake, run_dir=run_dir, judge_model="judge-x")
    )

    prompt, _ = fake.calls[0]
    assert package.task_id in prompt
    assert package.task_family in prompt
    assert package.line_of_business in prompt
    assert package.user_query in prompt
    assert "## Raw Workflow Output" in prompt
    assert "## Raw output" in prompt


def test_judge_workflow_raises_on_model_failure(tmp_path: Path) -> None:
    run_dir = create_workflow_run_dir(tmp_path / "runs")
    package = _make_package("task_a")
    write_context_package(run_dir, package)
    write_raw_output(run_dir, "task_a", "Output")

    class FailingClient:
        async def call_json(
            self, prompt: str, *, model: str | None = None
        ) -> dict:
            raise RuntimeError("model refused")

    with pytest.raises(WorkflowGenerationError) as exc:
        asyncio.run(
            judge_workflow(
                [package], client=FailingClient(), run_dir=run_dir, judge_model="judge-x"
            )
        )

    assert "task_a" in str(exc.value)
    assert "RuntimeError" in str(exc.value)


def test_judge_workflow_raises_on_invalid_response(tmp_path: Path) -> None:
    run_dir = create_workflow_run_dir(tmp_path / "runs")
    package = _make_package("task_a")
    write_context_package(run_dir, package)
    write_raw_output(run_dir, "task_a", "Output")

    fake = FakeJsonClient({"suggested_scores": {"field_extraction": 4}})

    with pytest.raises(WorkflowGenerationError) as exc:
        asyncio.run(
            judge_workflow(
                [package], client=fake, run_dir=run_dir, judge_model="judge-x"
            )
        )

    assert "task_a" in str(exc.value)
    assert "failed validation" in str(exc.value)

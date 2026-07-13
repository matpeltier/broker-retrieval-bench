import asyncio
import json
from pathlib import Path

import pytest

from broker_retrieval_bench.workflow.generator import run_workflow
from broker_retrieval_bench.workflow.models import (
    ContextDocument,
    ContextLimits,
    ContextPackage,
)
from broker_retrieval_bench.workflow.openrouter import WorkflowGenerationError
from broker_retrieval_bench.workflow.runs import (
    iter_context_packages,
    read_raw_output,
)


class FakeClient:
    """Test double for ``WorkflowClient`` that returns canned text."""

    def __init__(self, output: str = "# Canned output"):
        self._output = output
        self.calls: list[str] = []

    async def call_text(self, prompt: str, *, model: str | None = None) -> str:
        self.calls.append(prompt)
        return self._output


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


def test_run_workflow_writes_outputs_and_metadata(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    for subdir in ("context_packages", "raw_outputs", "metadata"):
        (run_dir / subdir).mkdir()

    packages = [_make_package("task_a"), _make_package("task_b")]
    fake = FakeClient("# Canned")

    task_ids = asyncio.run(
        run_workflow(packages, client=fake, run_dir=run_dir, eval_model="test/eval")
    )

    assert task_ids == ["task_a", "task_b"]
    assert len(fake.calls) == 2

    for task_id in ("task_a", "task_b"):
        assert (run_dir / "context_packages" / f"{task_id}.json").exists()
        assert read_raw_output(run_dir, task_id) == "# Canned"

        metadata_path = run_dir / "metadata" / f"{task_id}.json"
        assert metadata_path.exists()
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        assert metadata["task_id"] == task_id
        assert metadata["eval_model"] == "test/eval"
        assert metadata["prompt_chars"] > 0
        assert metadata["output_chars"] == len("# Canned")
        assert metadata["context_limits"]["included_documents"] == 1
        assert "created_at" in metadata


def test_run_workflow_returns_packages_in_input_order(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    for subdir in ("context_packages", "raw_outputs", "metadata"):
        (run_dir / subdir).mkdir()

    packages = [_make_package("task_z"), _make_package("task_a")]
    fake = FakeClient("out")

    task_ids = asyncio.run(
        run_workflow(packages, client=fake, run_dir=run_dir, eval_model="test/eval")
    )

    assert task_ids == ["task_z", "task_a"]


def test_run_workflow_persists_context_packages(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    for subdir in ("context_packages", "raw_outputs", "metadata"):
        (run_dir / subdir).mkdir()

    packages = [_make_package("task_a")]
    fake = FakeClient("out")

    asyncio.run(
        run_workflow(packages, client=fake, run_dir=run_dir, eval_model="test/eval")
    )

    loaded = list(iter_context_packages(run_dir))
    assert len(loaded) == 1
    assert loaded[0].task_id == "task_a"


def test_run_workflow_raises_on_failure(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    for subdir in ("context_packages", "raw_outputs", "metadata"):
        (run_dir / subdir).mkdir()

    class FailingClient:
        async def call_text(self, prompt: str, *, model: str | None = None) -> str:
            raise RuntimeError("model refused")

    packages = [_make_package("task_a")]

    with pytest.raises(WorkflowGenerationError) as exc:
        asyncio.run(
            run_workflow(packages, client=FailingClient(), run_dir=run_dir, eval_model="test/eval")
        )

    assert "task_a" in str(exc.value)
    assert "RuntimeError" in str(exc.value)


def test_run_workflow_partial_failure_reports_failed_task(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    for subdir in ("context_packages", "raw_outputs", "metadata"):
        (run_dir / subdir).mkdir()

    class MixedClient:
        async def call_text(self, prompt: str, *, model: str | None = None) -> str:
            if "task_bad" in prompt:
                raise RuntimeError("bad task")
            return "ok"

    packages = [_make_package("task_good"), _make_package("task_bad")]

    with pytest.raises(WorkflowGenerationError) as exc:
        asyncio.run(
            run_workflow(packages, client=MixedClient(), run_dir=run_dir, eval_model="test/eval")
        )

    assert "task_bad" in str(exc.value)
    assert "task_good" not in str(exc.value)

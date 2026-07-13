"""Judge-workflow: score raw workflow outputs against retrieved context."""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Protocol

from pydantic import ValidationError

from broker_retrieval_bench.workflow.models import ContextPackage, JudgeSuggestion
from broker_retrieval_bench.workflow.openrouter import WorkflowGenerationError
from broker_retrieval_bench.workflow.prompts import build_judge_prompt
from broker_retrieval_bench.workflow.runs import (
    read_raw_output,
    write_judge_suggestion,
)


class _JsonCaller(Protocol):
    """Minimal interface required by ``judge_workflow`` for model calls."""

    async def call_json(self, prompt: str, *, model: str | None = None) -> dict[str, Any]: ...


async def judge_workflow(
    packages: list[ContextPackage],
    *,
    client: _JsonCaller,
    run_dir: Path,
    judge_model: str,
) -> list[str]:
    """Judge the raw workflow output for each context package.

    For each package the raw output is read from ``run_dir/raw_outputs``,
    a judge prompt is built, and ``client.call_json`` is invoked with
    ``model=judge_model``. The returned JSON is validated as a
    ``JudgeSuggestion`` (with ``task_id`` forced to the package's task id) and
    persisted to ``run_dir/judge_suggestions/<task_id>.json``.

    Args:
        packages: Context packages to judge, in desired order.
        client: OpenRouter workflow client. A fake implementing ``call_json`` may
            be supplied for tests.
        run_dir: Workflow run directory where raw outputs and judge suggestions
            live.
        judge_model: Name of the judge model passed to ``client.call_json``.

    Returns:
        Task IDs processed, in the same order as ``packages``.

    Raises:
        WorkflowGenerationError: If one or more packages fail after retries or
            return data that does not validate as a ``JudgeSuggestion``.
    """

    async def _process_package(package: ContextPackage) -> str:
        raw_output = read_raw_output(run_dir, package.task_id)
        prompt = build_judge_prompt(package, raw_output)
        data = await client.call_json(prompt, model=judge_model)

        try:
            suggestion = JudgeSuggestion.model_validate(
                {**data, "task_id": package.task_id}
            )
        except ValidationError as exc:
            raise WorkflowGenerationError(
                f"judge response for {package.task_id} failed validation: {exc}"
            ) from exc

        write_judge_suggestion(run_dir, suggestion)
        return package.task_id

    results = await asyncio.gather(
        *(_process_package(pkg) for pkg in packages),
        return_exceptions=True,
    )

    task_ids: list[str] = []
    failures: list[tuple[str, BaseException]] = []
    for package, result in zip(packages, results):
        if isinstance(result, BaseException):
            failures.append((package.task_id, result))
        else:
            task_ids.append(result)

    if failures:
        summary = "; ".join(
            f"{task_id}: {type(exc).__name__}: {exc}" for task_id, exc in failures
        )
        raise WorkflowGenerationError(
            f"judge workflow failed for {len(failures)} task(s): {summary}"
        )

    return task_ids

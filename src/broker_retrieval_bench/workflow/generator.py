"""Run-workflow generator: call the eval model over context packages."""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path

from typing import Protocol

from broker_retrieval_bench.workflow.models import ContextPackage
from broker_retrieval_bench.workflow.openrouter import WorkflowGenerationError
from broker_retrieval_bench.workflow.prompts import build_eval_prompt


class _TextCaller(Protocol):
    """Minimal interface required by ``run_workflow`` for model calls."""

    async def call_text(self, prompt: str, *, model: str | None = None) -> str: ...
from broker_retrieval_bench.workflow.runs import (
    write_context_package,
    write_metadata,
    write_raw_output,
)


async def run_workflow(
    packages: list[ContextPackage],
    *,
    client: _TextCaller,
    run_dir: Path,
    eval_model: str,
) -> list[str]:
    """Run the eval model over each context package and persist outputs.

    Args:
        packages: Context packages to process, in desired order.
        client: OpenRouter workflow client. A fake implementing ``call_text`` may
            be supplied for tests.
        run_dir: Workflow run directory where files will be written.
        eval_model: Name of the evaluation model used for metadata.

    Returns:
        Task IDs processed, in the same order as ``packages``.

    Raises:
        WorkflowGenerationError: If one or more packages fail after retries.
    """

    async def _process_package(package: ContextPackage) -> str:
        prompt = build_eval_prompt(package)
        output = await client.call_text(prompt)

        write_context_package(run_dir, package)
        write_raw_output(run_dir, package.task_id, output)
        write_metadata(
            run_dir,
            package.task_id,
            {
                "task_id": package.task_id,
                "eval_model": eval_model,
                "prompt_chars": len(prompt),
                "output_chars": len(output),
                "created_at": datetime.now(timezone.utc).isoformat(),
                "context_limits": package.context_limits.model_dump(),
            },
        )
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
            f"workflow generation failed for {len(failures)} task(s): {summary}"
        )

    return task_ids

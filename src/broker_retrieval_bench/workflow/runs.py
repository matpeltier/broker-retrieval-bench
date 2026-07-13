"""Workflow run-directory layout and persistence helpers."""
from __future__ import annotations

from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from broker_retrieval_bench.workflow.config import WorkflowConfig
from broker_retrieval_bench.workflow.models import ContextPackage, JudgeSuggestion

WORKFLOW_RUNS_DIR = Path("runs/workflow")
RUN_SUBDIRS = ("context_packages", "raw_outputs", "metadata", "judge_suggestions")


class WorkflowRunError(Exception):
    """Raised when a workflow run directory is missing, malformed, or inconsistent."""


def _timestamp_for_run() -> str:
    """Return a timestamp string suitable for a run directory name."""
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")


def _unique_run_dir(base_dir: Path, timestamp: str) -> Path:
    """Find a non-colliding run directory under ``base_dir``."""
    run_dir = base_dir / timestamp
    if not run_dir.exists():
        return run_dir

    counter = 1
    while True:
        candidate = base_dir / f"{timestamp}_{counter}"
        if not candidate.exists():
            return candidate
        counter += 1


def create_workflow_run_dir(base_dir: str | Path = WORKFLOW_RUNS_DIR) -> Path:
    """Create a timestamped workflow run directory with all required subdirs.

    The directory name is ``runs/workflow/<YYYYmmddTHHMMSS>``. If a run already
    exists for the current second, a counter suffix (``_1``, ``_2``, ...) is
    appended until a unique name is found.

    Raises:
        WorkflowRunError: If the base directory cannot be created.

    Returns:
        The newly created run directory path.
    """
    base_dir = Path(base_dir)
    try:
        base_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise WorkflowRunError(f"cannot create workflow runs base dir: {base_dir}") from exc

    run_dir = _unique_run_dir(base_dir, _timestamp_for_run())
    run_dir.mkdir(parents=True, exist_ok=False)

    for subdir in RUN_SUBDIRS:
        (run_dir / subdir).mkdir(exist_ok=False)

    return run_dir


def write_run_config(
    run_dir: Path,
    config: WorkflowConfig,
    *,
    retrieval_run_path: str,
    workspace_dir: str,
    top_k: int,
    created_at: str | None = None,
) -> None:
    """Write ``config.yaml`` into ``run_dir``.

    The API key is intentionally NOT written to disk. Persisted keys:
    eval_model, judge_model, openrouter_base_url, gen_concurrency,
    max_context_chars, max_tasks, top_k, retrieval_run_path, workspace_dir,
    created_at.
    """
    if created_at is None:
        created_at = datetime.now(timezone.utc).isoformat()

    payload = {
        "eval_model": config.eval_model,
        "judge_model": config.judge_model,
        "openrouter_base_url": config.openrouter_base_url,
        "gen_concurrency": config.gen_concurrency,
        "max_context_chars": config.max_context_chars,
        "max_tasks": config.max_tasks,
        "top_k": top_k,
        "retrieval_run_path": retrieval_run_path,
        "workspace_dir": workspace_dir,
        "created_at": created_at,
    }

    config_path = run_dir / "config.yaml"
    with config_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(payload, fh, sort_keys=False)


def read_run_config(run_dir: Path) -> dict[str, Any]:
    """Read ``config.yaml`` from ``run_dir`` into a dictionary."""
    config_path = run_dir / "config.yaml"
    if not config_path.exists():
        raise WorkflowRunError(f"missing config.yaml in {run_dir}")

    with config_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)

    if data is None:
        return {}
    return data


def write_context_package(run_dir: Path, package: ContextPackage) -> None:
    """Persist a context package as ``context_packages/<task_id>.json``."""
    path = run_dir / "context_packages" / f"{package.task_id}.json"
    path.write_text(package.model_dump_json(indent=2), encoding="utf-8")


def write_raw_output(run_dir: Path, task_id: str, output: str) -> None:
    """Persist raw model output as ``raw_outputs/<task_id>.md``."""
    path = run_dir / "raw_outputs" / f"{task_id}.md"
    path.write_text(output, encoding="utf-8")


def write_metadata(run_dir: Path, task_id: str, metadata: dict[str, Any]) -> None:
    """Persist task metadata as ``metadata/<task_id>.json``."""
    import json

    path = run_dir / "metadata" / f"{task_id}.json"
    path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def iter_context_packages(run_dir: Path) -> Iterator[ContextPackage]:
    """Yield ``ContextPackage`` objects from ``run_dir/context_packages``."""
    packages_dir = run_dir / "context_packages"
    if not packages_dir.exists():
        raise WorkflowRunError(f"missing context_packages dir in {run_dir}")

    files = sorted(packages_dir.glob("*.json"), key=lambda p: p.stem)
    if not files:
        raise WorkflowRunError(f"no context packages found in {packages_dir}")

    for path in files:
        yield ContextPackage.model_validate_json(path.read_text(encoding="utf-8"))


def read_raw_output(run_dir: Path, task_id: str) -> str:
    """Read the raw model output for ``task_id`` from ``run_dir``."""
    path = run_dir / "raw_outputs" / f"{task_id}.md"
    if not path.exists():
        raise WorkflowRunError(f"missing raw output for task {task_id}: {path}")
    return path.read_text(encoding="utf-8")


def write_judge_suggestion(run_dir: Path, suggestion: JudgeSuggestion) -> None:
    """Persist a judge suggestion as ``judge_suggestions/<task_id>.json``."""
    path = run_dir / "judge_suggestions" / f"{suggestion.task_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(suggestion.model_dump_json(indent=2), encoding="utf-8")


def iter_judge_suggestions(run_dir: Path) -> Iterator[JudgeSuggestion]:
    """Yield ``JudgeSuggestion`` objects from ``run_dir/judge_suggestions``.

    Suggestions are yielded sorted by filename stem (the task id). If the
    ``judge_suggestions`` directory is missing or empty, the iterator is empty
    and no exception is raised.
    """
    suggestions_dir = run_dir / "judge_suggestions"
    if not suggestions_dir.exists():
        return iter(())

    files = sorted(suggestions_dir.glob("*.json"), key=lambda p: p.stem)
    for path in files:
        yield JudgeSuggestion.model_validate_json(path.read_text(encoding="utf-8"))


def read_judge_suggestion(run_dir: Path, task_id: str) -> JudgeSuggestion:
    """Read the judge suggestion for ``task_id`` from ``run_dir``.

    Raises:
        WorkflowRunError: If the suggestion file does not exist.
    """
    path = run_dir / "judge_suggestions" / f"{task_id}.json"
    if not path.exists():
        raise WorkflowRunError(f"missing judge suggestion for task {task_id}: {path}")
    return JudgeSuggestion.model_validate_json(path.read_text(encoding="utf-8"))

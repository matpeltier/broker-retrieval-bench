"""Load a Spec 3 retrieval run from ``results.jsonl``."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from broker_retrieval_bench.workflow.models import RetrievalRunRecord


class RetrievalRunError(Exception):
    """Raised when a retrieval run cannot be loaded or validated."""


def _resolve_results_path(path: str | os.PathLike) -> Path:
    """Resolve a path that may point to a directory or directly to ``results.jsonl``."""
    path = Path(path)
    if path.is_dir():
        return path / "results.jsonl"
    return path


def _parse_line(line: str, line_number: int) -> RetrievalRunRecord:
    """Parse and validate a single JSONL line into a ``RetrievalRunRecord``."""
    try:
        data: Any = json.loads(line)
    except json.JSONDecodeError as exc:
        raise RetrievalRunError(
            f"malformed JSON on line {line_number}: {exc.msg}"
        ) from exc

    try:
        return RetrievalRunRecord.model_validate(data)
    except Exception as exc:
        raise RetrievalRunError(
            f"schema validation failed on line {line_number}: {exc}"
        ) from exc


def load_retrieval_run(path: str | os.PathLike) -> list[RetrievalRunRecord]:
    """Load a retrieval run from ``results.jsonl``.

    ``path`` may be either a path to the ``results.jsonl`` file directly or a
    directory containing it. Blank lines in the JSONL file are skipped.

    Raises:
        RetrievalRunError: If the file or directory is missing, a line contains
            malformed JSON, a line fails schema validation, or the run contains
            no records.

    Returns:
        A list of ``RetrievalRunRecord`` objects in file order.
    """
    results_path = _resolve_results_path(path)

    if not results_path.exists():
        raise RetrievalRunError(f"retrieval run not found: {results_path}")

    if not results_path.is_file():
        raise RetrievalRunError(f"retrieval run path is not a file: {results_path}")

    records: list[RetrievalRunRecord] = []
    with results_path.open("r", encoding="utf-8") as fh:
        for line_number, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            records.append(_parse_line(line, line_number))

    if not records:
        raise RetrievalRunError("empty retrieval run")

    return records

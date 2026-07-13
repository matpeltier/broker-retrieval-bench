"""Gold retrieval-task data models."""
from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator

TaskFamily = Literal[
    "submission_context_assembly",
    "missing_document_check",
    "current_version_retrieval",
    "entity_disambiguation",
]

TASK_FAMILIES: tuple[TaskFamily, ...] = (
    "submission_context_assembly",
    "missing_document_check",
    "current_version_retrieval",
    "entity_disambiguation",
)


class RetrievalTask(BaseModel):
    task_id: str
    task_family: TaskFamily
    line_of_business: str
    client_id: str
    account_id: str
    target_year: int
    user_query: str
    required_documents: list[str]
    supporting_documents: list[str] = Field(default_factory=list)
    distractor_documents: list[str] = Field(default_factory=list)
    forbidden_documents: list[str] = Field(default_factory=list)
    evaluation_notes: str = ""

    @field_validator("required_documents")
    @classmethod
    def _at_least_one_required(cls, v: list[str]) -> list[str]:
        if not v:
            raise ValueError("each task must have at least one required document")
        return v


class GoldDataset(BaseModel):
    tasks: list[RetrievalTask]
    requested_count: int
    produced_count: int
    generation_seed: int


def load_tasks(path: Path) -> list[RetrievalTask]:
    """Load a YAML list of tasks from ``gold/retrieval_tasks.yaml``."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError(f"{path}: expected a YAML list of tasks, got {type(raw).__name__}")
    return [RetrievalTask(**item) for item in raw]

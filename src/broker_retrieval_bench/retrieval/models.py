"""Data shapes for retrieval and evaluation."""
from __future__ import annotations

from pydantic import BaseModel, Field

from broker_retrieval_bench.gold.models import RetrievalTask

__all__ = [
    "MetadataFilters",
    "RetrievalTask",
    "RetrievedDocument",
    "RunMetrics",
    "TaskMetrics",
    "TaskResult",
]


class MetadataFilters(BaseModel):
    client_id: str | None = None
    account_id: str | None = None
    line_of_business: str | None = None


class RetrievedDocument(BaseModel):
    document_id: str
    rank: int
    score: float
    path: str
    source_system: str
    document_type: str
    line_of_business: str | None = None
    label: str | None = None
    is_current_version: bool = True
    noise_tags: list[str] = Field(default_factory=list)
    bm25_rank: int | None = None
    bm25_score: float | None = None
    vector_rank: int | None = None
    vector_score: float | None = None
    hybrid_score: float | None = None


class TaskMetrics(BaseModel):
    recall_at_5: float
    recall_at_10: float
    mrr_at_10: float
    ndcg_at_10: float
    has_forbidden_at_10: bool
    has_wrong_version_at_10: bool
    has_wrong_version_at_1: bool = False
    has_wrong_version_at_3: bool = False
    has_wrong_version_at_5: bool = False
    stale_documents_in_top_10: int = 0
    has_wrong_entity_at_10: bool = False
    has_wrong_entity_at_1: bool = False
    has_wrong_entity_at_3: bool = False
    has_wrong_entity_at_5: bool = False
    wrong_entity_documents_in_top_10: int = 0
    noise_at_10: float


class TaskResult(BaseModel):
    task_id: str
    task_family: str
    line_of_business: str
    query: str
    top_k: int
    retrieved_documents: list[RetrievedDocument]
    metrics: TaskMetrics


class RunMetrics(BaseModel):
    recall_at_5: float
    recall_at_10: float
    mrr_at_10: float
    ndcg_at_10: float
    forbidden_at_10_rate: float
    wrong_version_at_10_rate: float
    wrong_version_at_1_rate: float = 0.0
    wrong_version_at_3_rate: float = 0.0
    wrong_version_at_5_rate: float = 0.0
    average_stale_documents_in_top_10: float = 0.0
    noise_at_10_rate: float
    wrong_entity_at_10_rate: float = 0.0
    wrong_entity_at_1_rate: float = 0.0
    wrong_entity_at_3_rate: float = 0.0
    wrong_entity_at_5_rate: float = 0.0
    average_wrong_entity_documents_in_top_10: float = 0.0
    num_tasks: int
    by_family: dict[str, dict[str, float]] = Field(default_factory=dict)
    by_line_of_business: dict[str, dict[str, float]] = Field(default_factory=dict)

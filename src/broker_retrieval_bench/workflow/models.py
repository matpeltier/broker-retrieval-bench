"""Pydantic models for the workflow evaluation subsystem."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, field_validator


SCORE_DIMENSIONS = (
    "field_extraction",
    "missing_information_detection",
    "contradiction_detection",
    "source_attribution",
    "risk_control",
    "actionability",
    "prioritization_and_friction_control",
)

ReviewStatus = Literal["suggested", "reviewed", "needs_review"]


class RetrievedDoc(BaseModel):
    rank: int
    document_id: str
    score: float
    label: str | None = None
    path: str
    source_system: str
    document_type: str
    is_current_version: bool = True


class RetrievalRunRecord(BaseModel):
    task_id: str
    task_family: str
    line_of_business: str
    query: str
    top_k: int
    retrieved_documents: list[RetrievedDoc]


class ContextDocument(BaseModel):
    document_id: str
    rank: int
    retrieval_score: float
    gold_label: str | None = None
    source_system: str
    document_type: str
    path: str
    is_current_version: bool = True
    text: str


class ContextLimits(BaseModel):
    max_chars: int
    truncated: bool
    included_documents: int
    dropped_documents: int


class DroppedDocumentRef(BaseModel):
    """Provenance for a retrieved document that was dropped from context (no text)."""

    document_id: str
    rank: int
    retrieval_score: float
    gold_label: str | None = None
    source_system: str
    document_type: str
    path: str
    is_current_version: bool = True


class ContextPackage(BaseModel):
    task_id: str
    user_query: str
    task_family: str
    line_of_business: str
    documents: list[ContextDocument]
    context_limits: ContextLimits
    dropped_document_refs: list[DroppedDocumentRef] = []


class JudgeSuggestion(BaseModel):
    task_id: str
    suggested_scores: dict[str, int]
    critical_failure: bool
    critical_failure_reason: str = ""
    rationale: str = ""
    review_required: bool = True

    @field_validator("suggested_scores")
    @classmethod
    def _validate_suggested_scores(cls, value: dict[str, int]) -> dict[str, int]:
        for dimension in SCORE_DIMENSIONS:
            if dimension not in value:
                raise ValueError(f"missing score dimension: {dimension}")
        for dimension, score in value.items():
            if dimension not in SCORE_DIMENSIONS:
                raise ValueError(f"unknown score dimension: {dimension}")
            if not 0 <= score <= 5:
                raise ValueError(
                    f"score for {dimension} must be between 0 and 5, got {score}"
                )
        return value

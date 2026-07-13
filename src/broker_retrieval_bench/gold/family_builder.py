"""Build unlabeled RetrievalTask skeletons from candidates + templates."""
from __future__ import annotations

from broker_retrieval_bench.gold.candidate_selector import TaskCandidate
from broker_retrieval_bench.gold.models import RetrievalTask, TaskFamily, TASK_FAMILIES
from broker_retrieval_bench.gold.query_templates import (
    LOB_LABELS,
    render_current_version_query,
    render_entity_disambiguation_query,
    render_missing_document_query,
    render_submission_context_query,
)

_FAMILY_SHORT = {
    "submission_context_assembly": "submission",
    "missing_document_check": "missing_doc",
    "current_version_retrieval": "current_version",
    "entity_disambiguation": "entity",
}


class TaskFamilyBuilder:
    """Turn a candidate into an unlabeled task for a given family."""

    def build(self, candidate: TaskCandidate, family: TaskFamily) -> RetrievalTask:
        label = LOB_LABELS.get(candidate.line_of_business, candidate.line_of_business)
        year = candidate.target_year
        name = candidate.client_name
        legal = candidate.legal_name
        if family == "submission_context_assembly":
            query = render_submission_context_query(client_name=name, year=year, lob_label=label)
        elif family == "missing_document_check":
            query = render_missing_document_query(client_name=name, year=year, lob_label=label)
        elif family == "current_version_retrieval":
            query = render_current_version_query(client_name=name, year=year, lob_label=label)
        else:
            query = render_entity_disambiguation_query(
                client_name=name, year=year, lob_label=label, legal_name=legal
            )
        client_slug = candidate.client_id.removeprefix("client_")
        task_id = f"task_{_FAMILY_SHORT[family]}_{client_slug}_{year}"
        return RetrievalTask(
            task_id=task_id,
            task_family=family,
            line_of_business=candidate.line_of_business,
            client_id=candidate.client_id,
            account_id=candidate.account_id,
            target_year=year,
            user_query=query,
            required_documents=["__placeholder__"],
            supporting_documents=[],
            distractor_documents=[],
            forbidden_documents=[],
            evaluation_notes="",
        )

    def build_all(self, candidate: TaskCandidate) -> list[RetrievalTask]:
        return [self.build(candidate, family) for family in TASK_FAMILIES]

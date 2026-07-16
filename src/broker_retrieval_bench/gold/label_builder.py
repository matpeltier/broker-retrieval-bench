"""Assign gold document labels from the workspace inventory."""
from __future__ import annotations

from broker_retrieval_bench.gold.models import RetrievalTask
from broker_retrieval_bench.gold.normalization import EO_SLUG, normalize_line_of_business
from broker_retrieval_bench.models import Document, DocumentType, Workspace

_PLACEHOLDER = "__placeholder__"

SUPPORTING_TYPES = {
    DocumentType.EMAIL_THREAD,
    DocumentType.REGISTRY_EXTRACT,
    DocumentType.NOTE,
}
NOISE_DISTRACTOR = {"stale_version", "duplicate", "distractor", "outdated_requirements", "misnamed"}


class GoldLabelBuilder:
    """Fill the four label categories from workspace documents."""

    def assign(self, task: RetrievalTask, workspace: Workspace) -> RetrievalTask:
        lob_by_policy: dict[str, str] = {}
        for p in workspace.policies:
            try:
                lob_by_policy[p.policy_id] = normalize_line_of_business(p.product)
            except ValueError:
                continue
        lob = task.line_of_business
        is_eo = lob == EO_SLUG
        client_id = task.client_id
        account_id = task.account_id

        required: list[str] = []
        supporting: list[str] = []
        distractor: list[str] = []
        forbidden: list[str] = []

        for doc in sorted(workspace.documents, key=lambda d: d.document_id):
            category = self._classify(
                doc,
                task_family=task.task_family,
                client_id=client_id,
                account_id=account_id,
                lob=lob,
                is_eo=is_eo,
                lob_by_policy=lob_by_policy,
            )
            if category:
                {"required": required, "supporting": supporting, "distractor": distractor, "forbidden": forbidden}[
                    category
                ].append(doc.document_id)

        if not required:
            return task.model_copy()
        return task.model_copy(
            update={
                "required_documents": required,
                "supporting_documents": supporting,
                "distractor_documents": distractor,
                "forbidden_documents": forbidden,
            }
        )

    @staticmethod
    def _classify(
        doc: Document,
        *,
        task_family: str,
        client_id: str,
        account_id: str,
        lob: str,
        is_eo: bool,
        lob_by_policy: dict[str, str],
    ) -> str | None:
        tags = set(doc.noise_tags or [])
        doc_lob = lob_by_policy.get(doc.policy_id) if doc.policy_id else None

        # Forbidden: wrong entity / wrong client / wrong lob for E&O current policy.
        if "wrong_entity" in tags:
            return "forbidden"
        if doc.client_id is not None and doc.client_id != client_id:
            return "forbidden"
        if (
            is_eo
            and doc.document_type == DocumentType.POLICY
            and doc.is_current_version
            and doc_lob is not None
            and doc_lob != lob
        ):
            return "forbidden"

        # Required: current policy of the task LOB.
        if (
            doc.document_type == DocumentType.POLICY
            and doc.is_current_version
            and doc_lob == lob
            and not doc.is_duplicate_of
            and "duplicate" not in tags
        ):
            return "required"

        # Family-specific required and supporting documents.
        if task_family == "current_version_retrieval":
            # Current loss run scoped to the SAME LOB as the task.
            if doc.document_type == DocumentType.LOSS_RUN:
                if doc.account_id in (None, account_id) and doc.client_id in (None, client_id):
                    if doc.is_current_version and (doc_lob is None or doc_lob == lob):
                        return "required"
            # Useful context, but not strictly required to answer the query.
            if doc.document_type == DocumentType.QUESTIONNAIRE:
                if doc.account_id in (None, account_id) and doc.client_id in (None, client_id):
                    if doc.is_current_version and (doc_lob is None or doc_lob == lob):
                        return "supporting"
            if doc.document_type == DocumentType.CRM_RECORD:
                if doc.account_id in (None, account_id) and doc.client_id in (None, client_id):
                    return "supporting"
            if doc.document_type == DocumentType.CARRIER_REQUIREMENTS and doc.client_id == client_id:
                return "supporting"
        elif task_family == "submission_context_assembly":
            # Full submission needs loss runs, questionnaires, CRM and carrier requirements.
            if doc.document_type in (DocumentType.LOSS_RUN, DocumentType.QUESTIONNAIRE):
                if doc.account_id in (None, account_id) and doc.client_id in (None, client_id):
                    if doc.is_current_version and (doc_lob is None or doc_lob == lob):
                        return "required"
            if doc.document_type == DocumentType.CRM_RECORD:
                if doc.account_id in (None, account_id) and doc.client_id in (None, client_id):
                    return "required"
            if doc.document_type == DocumentType.CARRIER_REQUIREMENTS and doc.client_id == client_id:
                return "required"
        elif task_family == "missing_document_check":
            # The checklist to verify against.
            if doc.document_type == DocumentType.CARRIER_REQUIREMENTS and doc.client_id == client_id:
                return "required"
            # Present-around-the-missing-one context.
            if doc.document_type in (DocumentType.LOSS_RUN, DocumentType.QUESTIONNAIRE):
                if doc.account_id in (None, account_id) and doc.client_id in (None, client_id):
                    if doc.is_current_version and (doc_lob is None or doc_lob == lob):
                        return "supporting"
            if doc.document_type == DocumentType.CRM_RECORD:
                if doc.account_id in (None, account_id) and doc.client_id in (None, client_id):
                    return "supporting"
        elif task_family == "entity_disambiguation":
            # Identifier-resolution anchor.
            if doc.document_type == DocumentType.CRM_RECORD:
                if doc.account_id in (None, account_id) and doc.client_id in (None, client_id):
                    return "required"
            # Supporting evidence for the resolved entity.
            if doc.document_type == DocumentType.REGISTRY_EXTRACT and doc.client_id in (None, client_id):
                return "supporting"

        # Supporting: cross-LOB current policies for submission context assembly.
        if (
            task_family == "submission_context_assembly"
            and doc.document_type == DocumentType.POLICY
            and doc.is_current_version
            and doc_lob is not None
            and doc_lob != lob
            and not doc.is_duplicate_of
            and "duplicate" not in tags
        ):
            return "supporting"

        # Forbidden: stale same-LOB policies for E&O tasks, and for entity disambiguation.
        if (
            not doc.is_current_version
            and doc.document_type == DocumentType.POLICY
            and doc_lob == lob
            and (is_eo or task_family == "entity_disambiguation")
        ):
            return "forbidden"

        # Distractors: stale / duplicate / tagged.
        if not doc.is_current_version and doc.document_type in (
            DocumentType.POLICY,
            DocumentType.LOSS_RUN,
            DocumentType.QUESTIONNAIRE,
        ):
            return "distractor"
        if doc.is_duplicate_of:
            return "distractor"
        if tags & NOISE_DISTRACTOR:
            return "distractor"

        # Supporting.
        if doc.document_type in SUPPORTING_TYPES and doc.client_id in (None, client_id):
            return "supporting"

        return None

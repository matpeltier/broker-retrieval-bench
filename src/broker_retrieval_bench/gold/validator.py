"""Validate generated gold tasks against the workspace."""
from __future__ import annotations

from broker_retrieval_bench.gold.models import RetrievalTask
from broker_retrieval_bench.gold.normalization import normalize_line_of_business
from broker_retrieval_bench.models import Workspace

_PLACEHOLDER = "__placeholder__"


class GoldValidationError(Exception):
    """Raised when a generated task violates the gold invariants."""


class TaskValidator:
    def validate(
        self, tasks: list[RetrievalTask], workspace: Workspace
    ) -> list[RetrievalTask]:
        existing = {d.document_id for d in workspace.documents}
        seen_ids: set[str] = set()

        account_lobs = self._account_lobs(workspace)

        for t in tasks:
            if t.task_id in seen_ids:
                raise GoldValidationError(f"duplicate task_id: {t.task_id}")
            seen_ids.add(t.task_id)

            all_refs = (
                t.required_documents
                + t.supporting_documents
                + t.distractor_documents
                + t.forbidden_documents
            )
            if _PLACEHOLDER in all_refs:
                raise GoldValidationError(f"{t.task_id}: placeholder document id remained")
            missing = [r for r in all_refs if r not in existing]
            if missing:
                raise GoldValidationError(f"{t.task_id}: unknown document ids: {missing}")
            if not t.required_documents:
                raise GoldValidationError(f"{t.task_id}: no required documents")

            # disjointness
            sets = {
                "required": set(t.required_documents),
                "supporting": set(t.supporting_documents),
                "distractor": set(t.distractor_documents),
                "forbidden": set(t.forbidden_documents),
            }
            names = list(sets)
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    overlap = sets[names[i]] & sets[names[j]]
                    if overlap:
                        raise GoldValidationError(
                            f"{t.task_id}: {overlap} in both {names[i]} and {names[j]}"
                        )

            # lob consistency with the account
            allowed = account_lobs.get(t.account_id, set())
            if allowed and t.line_of_business not in allowed:
                raise GoldValidationError(
                    f"{t.task_id}: lob {t.line_of_business!r} not consistent with account "
                    f"{t.account_id} (allowed: {sorted(allowed)})"
                )

        return tasks

    @staticmethod
    def _account_lobs(workspace: Workspace) -> dict[str, set[str]]:
        client_accounts = {a.account_id: a.client_id for a in workspace.accounts}
        out: dict[str, set[str]] = {}
        for p in workspace.policies:
            for account in workspace.accounts:
                if account.client_id == p.client_id:
                    try:
                        out.setdefault(account.account_id, set()).add(
                            normalize_line_of_business(p.product)
                        )
                    except ValueError:
                        continue
        # also honor account.active_lines
        for account in workspace.accounts:
            for line in account.active_lines:
                try:
                    out.setdefault(account.account_id, set()).add(normalize_line_of_business(line))
                except ValueError:
                    continue
        return out

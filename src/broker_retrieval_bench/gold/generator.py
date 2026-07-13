"""Orchestrate gold task generation."""
from __future__ import annotations

from broker_retrieval_bench.gold.candidate_selector import TaskCandidateSelector
from broker_retrieval_bench.gold.family_builder import TaskFamilyBuilder
from broker_retrieval_bench.gold.label_builder import GoldLabelBuilder
from broker_retrieval_bench.gold.models import GoldDataset, RetrievalTask
from broker_retrieval_bench.gold.normalization import EO_SLUG
from broker_retrieval_bench.gold.validator import GoldValidationError, TaskValidator
from broker_retrieval_bench.models import Workspace

_PLACEHOLDER = "__placeholder__"


class GoldGenerationError(Exception):
    """Raised when gold task generation fails."""


class GoldTaskGenerator:
    def __init__(self) -> None:
        self._selector = TaskCandidateSelector()
        self._families = TaskFamilyBuilder()
        self._labeler = GoldLabelBuilder()
        self._validator = TaskValidator()

    def generate(
        self, workspace: Workspace, requested_count: int, seed: int
    ) -> GoldDataset:
        candidates = self._selector.select(workspace, requested_count)
        tasks: list[RetrievalTask] = []
        for candidate in candidates:
            for skeleton in self._families.build_all(candidate):
                labeled = self._labeler.assign(skeleton, workspace)
                # keep only tasks with real required docs (drop placeholder-only)
                if labeled.required_documents and _PLACEHOLDER not in labeled.required_documents:
                    tasks.append(labeled)

        try:
            tasks = self._validator.validate(tasks, workspace)
        except GoldValidationError as exc:
            raise GoldGenerationError(str(exc)) from exc

        tasks = self._rank_and_cap(tasks, requested_count)
        tasks = sorted(tasks, key=lambda t: t.task_id)
        return GoldDataset(
            tasks=tasks,
            requested_count=requested_count,
            produced_count=len(tasks),
            generation_seed=seed,
        )

    @staticmethod
    def _rank_and_cap(tasks: list[RetrievalTask], requested_count: int) -> list[RetrievalTask]:
        if len(tasks) <= requested_count:
            return tasks
        # Prefer E&O and tasks with distractors/forbidden (richer signal).
        def key(t: RetrievalTask) -> tuple:
            is_eo = t.line_of_business == EO_SLUG
            rich = bool(t.distractor_documents) or bool(t.forbidden_documents)
            return (0 if is_eo else 1, 0 if rich else 1, t.task_id)

        return sorted(tasks, key=key)[:requested_count]

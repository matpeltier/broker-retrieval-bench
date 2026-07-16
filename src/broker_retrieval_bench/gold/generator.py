"""Orchestrate gold task generation."""
from __future__ import annotations

from broker_retrieval_bench.gold.candidate_selector import TaskCandidateSelector
from broker_retrieval_bench.gold.family_builder import TaskFamilyBuilder
from broker_retrieval_bench.gold.label_builder import GoldLabelBuilder
from broker_retrieval_bench.gold.models import GoldDataset, RetrievalTask, TASK_FAMILIES
from broker_retrieval_bench.gold.normalization import EO_SLUG
from broker_retrieval_bench.gold.validator import GoldValidationError, TaskValidator
from broker_retrieval_bench.models import Workspace
from broker_retrieval_bench.rng import make_rng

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
        rng = make_rng(seed)
        candidates = self._selector.select(workspace, requested_count, seed=seed)
        tasks: list[RetrievalTask] = []
        for candidate in candidates:
            for skeleton in self._families.build_all(candidate, rng=rng):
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
        """Select tasks balancing the four families and E&O vs non-E&O.

        First guarantee each TaskFamily ``requested_count // len(TASK_FAMILIES)``
        seats, split by LOB (E&O vs non-E&O). Unused family seats flow to the other
        side within the same family. Remaining seats are filled from the global
        leftover pool while preserving the overall E&O / non-E&O ratio.
        """
        if len(tasks) <= requested_count:
            return tasks

        buckets: dict[str, list[RetrievalTask]] = {family: [] for family in TASK_FAMILIES}
        for t in tasks:
            buckets[t.task_family].append(t)

        quota = requested_count // len(TASK_FAMILIES)
        eo_per_family = round(quota * TaskCandidateSelector.EO_FRACTION)
        non_eo_per_family = quota - eo_per_family

        selected: list[RetrievalTask] = []
        selected_ids: set[str] = set()

        for family in TASK_FAMILIES:
            bucket = buckets[family]
            eo_bucket = sorted(
                [t for t in bucket if t.line_of_business == EO_SLUG],
                key=lambda t: t.task_id,
            )
            non_eo_bucket = sorted(
                [t for t in bucket if t.line_of_business != EO_SLUG],
                key=lambda t: t.task_id,
            )

            take_eo = min(eo_per_family, len(eo_bucket))
            take_non_eo = min(non_eo_per_family, len(non_eo_bucket))
            family_selected = eo_bucket[:take_eo] + non_eo_bucket[:take_non_eo]

            family_remaining = quota - len(family_selected)
            if family_remaining > 0:
                # One side is short; give its unused seats to the other side.
                if len(non_eo_bucket) < non_eo_per_family:
                    preferred = eo_bucket[take_eo:]
                elif len(eo_bucket) < eo_per_family:
                    preferred = non_eo_bucket[take_non_eo:]
                else:
                    preferred = sorted(
                        eo_bucket[take_eo:] + non_eo_bucket[take_non_eo:],
                        key=lambda t: t.task_id,
                    )
                for t in preferred:
                    if len(family_selected) >= quota:
                        break
                    if t.task_id not in selected_ids:
                        family_selected.append(t)

            for t in family_selected:
                selected.append(t)
                selected_ids.add(t.task_id)

        # Global leftover fill while preserving the overall 80/20 split.
        leftover = [t for t in tasks if t.task_id not in selected_ids]
        remaining = requested_count - len(selected)
        if remaining > 0 and leftover:
            selected_eo = sum(1 for t in selected if t.line_of_business == EO_SLUG)
            selected_non_eo = len(selected) - selected_eo

            target_eo = round(requested_count * TaskCandidateSelector.EO_FRACTION)
            target_non_eo = requested_count - target_eo

            need_eo = max(0, target_eo - selected_eo)
            need_non_eo = max(0, target_non_eo - selected_non_eo)

            leftover_eo = sorted(
                [t for t in leftover if t.line_of_business == EO_SLUG],
                key=lambda t: t.task_id,
            )
            leftover_non_eo = sorted(
                [t for t in leftover if t.line_of_business != EO_SLUG],
                key=lambda t: t.task_id,
            )

            used_ids: set[str] = set()

            def _take(pool: list[RetrievalTask], n: int) -> list[RetrievalTask]:
                taken: list[RetrievalTask] = []
                for t in pool:
                    if len(taken) >= n:
                        break
                    if t.task_id not in used_ids:
                        taken.append(t)
                        used_ids.add(t.task_id)
                return taken

            selected.extend(_take(leftover_eo, need_eo))
            selected.extend(_take(leftover_non_eo, need_non_eo))

            still_needed = requested_count - len(selected)
            if still_needed > 0:
                # Fall back to the opposite pool, then any remaining leftover.
                fallback = sorted(
                    [t for t in leftover if t.task_id not in used_ids],
                    key=lambda t: t.task_id,
                )
                selected.extend(fallback[:still_needed])

        return selected

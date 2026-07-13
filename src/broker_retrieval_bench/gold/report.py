"""Human-readable task generation report."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

from broker_retrieval_bench.gold.models import GoldDataset
from broker_retrieval_bench.gold.normalization import EO_SLUG

_STALE_TAGS = {"stale_version"}
_WRONG_ENTITY_TAGS = {"wrong_entity"}


def render_task_generation_report(dataset: GoldDataset) -> str:
    tasks = dataset.tasks
    by_family = Counter(t.task_family for t in tasks)
    by_lob = Counter(t.line_of_business for t in tasks)
    eo = sum(1 for t in tasks if t.line_of_business == EO_SLUG)
    non_eo = len(tasks) - eo
    stale = sum(1 for t in tasks if _has_stale_distractor(t))
    wrong_entity = sum(1 for t in tasks if _has_wrong_entity(t))
    missing_doc = by_family.get("missing_document_check", 0)

    lines = [
        "# Task Generation Report",
        "",
        f"- Requested tasks: {dataset.requested_count}",
        f"- Produced tasks: {dataset.produced_count}",
        f"- Generation seed: {dataset.generation_seed}",
        "",
        "## Tasks by family",
        "",
    ]
    for family, n in sorted(by_family.items()):
        lines.append(f"- {family}: {n}")
    lines += ["", "## Tasks by line of business", ""]
    for lob, n in sorted(by_lob.items()):
        lines.append(f"- {lob}: {n}")
    lines += [
        "",
        "## E&O vs non-E&O",
        "",
        f"- E&O / Professional Liability: {eo}",
        f"- non-E&O control: {non_eo}",
        "",
        "## Distractor coverage",
        "",
        f"- Tasks with stale-version distractors: {stale}",
        f"- Tasks with wrong-entity distractors/forbidden: {wrong_entity}",
        f"- Missing-document-check tasks: {missing_doc}",
        "",
    ]
    return "\n".join(lines)


def write_task_generation_report(dataset: GoldDataset, path: Path) -> None:
    Path(path).write_text(render_task_generation_report(dataset), encoding="utf-8")


def _has_stale_distractor(task) -> bool:
    # Stale versions are referenced by id; we infer from id suffix heuristics is fragile,
    # so the report relies on dataset task metadata. We approximate: any distractor id
    # ending in _stale/_duplicate counts as stale. The generator tags tasks via
    # GoldDataset is plain; to keep the report robust we accept either naming or an
    # optional notes marker. Here we use id suffix.
    return any(
        d.endswith("_stale") or d.endswith("_duplicate")
        for d in task.distractor_documents
    )


def _has_wrong_entity(task) -> bool:
    return any("parent_company" in d or "cyber" in d for d in task.forbidden_documents)

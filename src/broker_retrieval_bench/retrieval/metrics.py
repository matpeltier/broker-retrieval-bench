"""Retrieval evaluation metrics."""
from __future__ import annotations

import math
from collections import defaultdict

from broker_retrieval_bench.gold.models import RetrievalTask
from broker_retrieval_bench.retrieval.models import RetrievedDocument, RunMetrics, TaskMetrics


_GAIN = {"required": 3, "supporting": 1, "distractor": 0, "forbidden": 0}


class MetricDataInconsistencyError(ValueError):
    """Raised when a document's noise_tags disagree with is_current_version."""


def _label(doc_id: str, task: RetrievalTask) -> str | None:
    if doc_id in task.required_documents:
        return "required"
    if doc_id in task.supporting_documents:
        return "supporting"
    if doc_id in task.distractor_documents:
        return "distractor"
    if doc_id in task.forbidden_documents:
        return "forbidden"
    return None


def recall_at_k(required: list[str], retrieved_ids: list[str], k: int) -> float:
    if not required:
        return 0.0
    found = set(required) & set(retrieved_ids[:k])
    return len(found) / len(required)


def mrr_at_10(required: list[str], retrieved_ids: list[str]) -> float:
    required_set = set(required)
    for rank, doc_id in enumerate(retrieved_ids[:10], start=1):
        if doc_id in required_set:
            return 1.0 / rank
    return 0.0


def ndcg_at_10(label_by_docid: dict[str, str]) -> float:
    gains = [_GAIN.get(label, 0) for label in label_by_docid.values()]
    dcg = sum(gain / math.log2(rank + 1) for rank, gain in enumerate(gains, start=1))
    ideal_gains = sorted(gains, reverse=True)
    idcg = sum(gain / math.log2(rank + 1) for rank, gain in enumerate(ideal_gains, start=1))
    return dcg / idcg if idcg > 0 else 0.0


def has_forbidden_at_10(forbidden: list[str], retrieved_ids: list[str]) -> bool:
    return bool(set(forbidden) & set(retrieved_ids[:10]))


def _is_stale_doc(doc: RetrievedDocument, task: RetrievalTask) -> bool:
    """Return True when ``doc`` looks like a stale/wrong-version policy or loss run."""
    expected_current = set(task.required_documents) | set(task.supporting_documents)
    if (
        doc.document_type in {"policy", "loss_run"}
        and not doc.is_current_version
        and doc.document_id in expected_current
    ):
        return True
    if doc.document_id in task.forbidden_documents and any(
        tag in doc.noise_tags for tag in {"stale_version"}
    ):
        return True
    # Belt-and-suspenders: catch stale same-LOB policies / loss runs even if the
    # labeler did not route them to forbidden_documents.
    if (
        doc.document_type in {"policy", "loss_run"}
        and not doc.is_current_version
        and doc.line_of_business == task.line_of_business
        and "stale_version" in doc.noise_tags
    ):
        return True
    return False


def _is_wrong_entity_doc(doc: RetrievedDocument, task: RetrievalTask | None = None) -> bool:
    """Return True when ``doc`` is a wrong-entity result (different entity, tagged ``wrong_entity``)."""
    return "wrong_entity" in doc.noise_tags


def count_stale_in_top_n(retrieved: list[RetrievedDocument], task: RetrievalTask, n: int) -> int:
    return sum(1 for doc in retrieved[:n] if _is_stale_doc(doc, task))


def count_wrong_entity_in_top_n(retrieved: list[RetrievedDocument], task: RetrievalTask, n: int) -> int:
    return sum(1 for doc in retrieved[:n] if _is_wrong_entity_doc(doc, task))


def has_wrong_version_at_n(retrieved: list[RetrievedDocument], task: RetrievalTask, n: int) -> bool:
    return count_stale_in_top_n(retrieved, task, n) > 0


def has_wrong_entity_at_n(retrieved: list[RetrievedDocument], task: RetrievalTask, n: int) -> bool:
    return count_wrong_entity_in_top_n(retrieved, task, n) > 0


def has_wrong_version_at_10(retrieved_top10: list[RetrievedDocument], task: RetrievalTask) -> bool:
    return has_wrong_version_at_n(retrieved_top10, task, 10)


def noise_at_10(retrieved_top10: list[RetrievedDocument], task: RetrievalTask) -> float:
    if not retrieved_top10:
        return 0.0
    labels = [_label(doc.document_id, task) for doc in retrieved_top10[:10]]
    noisy = sum(1 for label in labels if label in {"distractor", "forbidden"})
    return noisy / len(labels)


def _validate_stale_consistency(doc: RetrievedDocument) -> None:
    """If noise_tags claim stale_version, the doc must not be the current version."""
    if "stale_version" in doc.noise_tags and doc.is_current_version:
        raise MetricDataInconsistencyError(
            f"Document {doc.document_id} has noise_tags=['stale_version'] but "
            f"is_current_version=True; these fields disagree."
        )


def compute_task_metrics(task: RetrievalTask, retrieved: list[RetrievedDocument], top_k: int) -> TaskMetrics:
    for doc in retrieved:
        _validate_stale_consistency(doc)
    retrieved_ids = [doc.document_id for doc in retrieved]
    label_by_docid = {
        doc.document_id: label for doc in retrieved[:10] if (label := _label(doc.document_id, task))
    }
    return TaskMetrics(
        recall_at_5=recall_at_k(task.required_documents, retrieved_ids, 5),
        recall_at_10=recall_at_k(task.required_documents, retrieved_ids, 10),
        mrr_at_10=mrr_at_10(task.required_documents, retrieved_ids),
        ndcg_at_10=ndcg_at_10(label_by_docid),
        has_forbidden_at_10=has_forbidden_at_10(task.forbidden_documents, retrieved_ids),
        has_wrong_version_at_10=has_wrong_version_at_10(retrieved, task),
        has_wrong_version_at_1=has_wrong_version_at_n(retrieved, task, 1),
        has_wrong_version_at_3=has_wrong_version_at_n(retrieved, task, 3),
        has_wrong_version_at_5=has_wrong_version_at_n(retrieved, task, 5),
        stale_documents_in_top_10=count_stale_in_top_n(retrieved, task, 10),
        has_wrong_entity_at_10=has_wrong_entity_at_n(retrieved, task, 10),
        has_wrong_entity_at_1=has_wrong_entity_at_n(retrieved, task, 1),
        has_wrong_entity_at_3=has_wrong_entity_at_n(retrieved, task, 3),
        has_wrong_entity_at_5=has_wrong_entity_at_n(retrieved, task, 5),
        wrong_entity_documents_in_top_10=count_wrong_entity_in_top_n(retrieved, task, 10),
        noise_at_10=noise_at_10(retrieved, task),
    )


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _metrics_dict(values: list[TaskMetrics]) -> dict[str, float]:
    if not values:
        return {}
    return {
        "recall_at_5": _mean([m.recall_at_5 for m in values]),
        "recall_at_10": _mean([m.recall_at_10 for m in values]),
        "mrr_at_10": _mean([m.mrr_at_10 for m in values]),
        "ndcg_at_10": _mean([m.ndcg_at_10 for m in values]),
        "forbidden_at_10_rate": _mean([1.0 if m.has_forbidden_at_10 else 0.0 for m in values]),
        "wrong_version_at_10_rate": _mean([1.0 if m.has_wrong_version_at_10 else 0.0 for m in values]),
        "wrong_version_at_1_rate": _mean([1.0 if m.has_wrong_version_at_1 else 0.0 for m in values]),
        "wrong_version_at_3_rate": _mean([1.0 if m.has_wrong_version_at_3 else 0.0 for m in values]),
        "wrong_version_at_5_rate": _mean([1.0 if m.has_wrong_version_at_5 else 0.0 for m in values]),
        "average_stale_documents_in_top_10": _mean([float(m.stale_documents_in_top_10) for m in values]),
        "noise_at_10_rate": _mean([m.noise_at_10 for m in values]),
        "wrong_entity_at_10_rate": _mean([1.0 if m.has_wrong_entity_at_10 else 0.0 for m in values]),
        "wrong_entity_at_1_rate": _mean([1.0 if m.has_wrong_entity_at_1 else 0.0 for m in values]),
        "wrong_entity_at_3_rate": _mean([1.0 if m.has_wrong_entity_at_3 else 0.0 for m in values]),
        "wrong_entity_at_5_rate": _mean([1.0 if m.has_wrong_entity_at_5 else 0.0 for m in values]),
        "average_wrong_entity_documents_in_top_10": _mean([float(m.wrong_entity_documents_in_top_10) for m in values]),
    }


def aggregate(task_results: list[TaskResult]) -> RunMetrics:
    if not task_results:
        return RunMetrics(
            recall_at_5=0.0,
            recall_at_10=0.0,
            mrr_at_10=0.0,
            ndcg_at_10=0.0,
            forbidden_at_10_rate=0.0,
            wrong_version_at_10_rate=0.0,
            wrong_version_at_1_rate=0.0,
            wrong_version_at_3_rate=0.0,
            wrong_version_at_5_rate=0.0,
            average_stale_documents_in_top_10=0.0,
            noise_at_10_rate=0.0,
            wrong_entity_at_10_rate=0.0,
            wrong_entity_at_1_rate=0.0,
            wrong_entity_at_3_rate=0.0,
            wrong_entity_at_5_rate=0.0,
            average_wrong_entity_documents_in_top_10=0.0,
            num_tasks=0,
            by_family={},
            by_line_of_business={},
        )
    metrics = [r.metrics for r in task_results]
    by_family: dict[str, list[TaskMetrics]] = defaultdict(list)
    by_lob: dict[str, list[TaskMetrics]] = defaultdict(list)
    for result in task_results:
        by_family[result.task_family].append(result.metrics)
        by_lob[result.line_of_business].append(result.metrics)

    return RunMetrics(
        recall_at_5=_mean([m.recall_at_5 for m in metrics]),
        recall_at_10=_mean([m.recall_at_10 for m in metrics]),
        mrr_at_10=_mean([m.mrr_at_10 for m in metrics]),
        ndcg_at_10=_mean([m.ndcg_at_10 for m in metrics]),
        forbidden_at_10_rate=_mean([1.0 if m.has_forbidden_at_10 else 0.0 for m in metrics]),
        wrong_version_at_10_rate=_mean([1.0 if m.has_wrong_version_at_10 else 0.0 for m in metrics]),
        wrong_version_at_1_rate=_mean([1.0 if m.has_wrong_version_at_1 else 0.0 for m in metrics]),
        wrong_version_at_3_rate=_mean([1.0 if m.has_wrong_version_at_3 else 0.0 for m in metrics]),
        wrong_version_at_5_rate=_mean([1.0 if m.has_wrong_version_at_5 else 0.0 for m in metrics]),
        average_stale_documents_in_top_10=_mean([float(m.stale_documents_in_top_10) for m in metrics]),
        noise_at_10_rate=_mean([m.noise_at_10 for m in metrics]),
        wrong_entity_at_10_rate=_mean([1.0 if m.has_wrong_entity_at_10 else 0.0 for m in metrics]),
        wrong_entity_at_1_rate=_mean([1.0 if m.has_wrong_entity_at_1 else 0.0 for m in metrics]),
        wrong_entity_at_3_rate=_mean([1.0 if m.has_wrong_entity_at_3 else 0.0 for m in metrics]),
        wrong_entity_at_5_rate=_mean([1.0 if m.has_wrong_entity_at_5 else 0.0 for m in metrics]),
        average_wrong_entity_documents_in_top_10=_mean([float(m.wrong_entity_documents_in_top_10) for m in metrics]),
        num_tasks=len(task_results),
        by_family={family: _metrics_dict(items) for family, items in by_family.items()},
        by_line_of_business={lob: _metrics_dict(items) for lob, items in by_lob.items()},
    )

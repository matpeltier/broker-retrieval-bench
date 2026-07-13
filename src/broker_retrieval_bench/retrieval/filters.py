"""Map a gold RetrievalTask to metadata filters."""
from __future__ import annotations

from broker_retrieval_bench.gold.models import RetrievalTask
from broker_retrieval_bench.retrieval.models import MetadataFilters


def build_filters(task: RetrievalTask) -> MetadataFilters:
    return MetadataFilters(
        client_id=task.client_id,
        account_id=task.account_id,
        line_of_business=task.line_of_business,
    )

"""Gold retrieval-task generation."""
from __future__ import annotations

from broker_retrieval_bench.gold.generator import GoldGenerationError, GoldTaskGenerator
from broker_retrieval_bench.gold.models import GoldDataset, RetrievalTask, load_tasks

__all__ = [
    "GoldDataset",
    "GoldGenerationError",
    "GoldTaskGenerator",
    "RetrievalTask",
    "load_tasks",
]

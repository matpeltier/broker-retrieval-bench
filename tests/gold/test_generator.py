"""Tests for the gold task generation pipeline."""
from __future__ import annotations

from collections import Counter

from broker_retrieval_bench.gold.generator import GoldTaskGenerator
from broker_retrieval_bench.gold.models import RetrievalTask, TASK_FAMILIES
from broker_retrieval_bench.gold.normalization import EO_SLUG

from ._workspace_factory import build_tiny_workspace, build_empty_workspace


def test_generate_returns_dataset():
    w = build_tiny_workspace()
    ds = GoldTaskGenerator().generate(w, requested_count=50, seed=42)
    assert ds.requested_count == 50
    assert ds.produced_count == len(ds.tasks)
    assert ds.generation_seed == 42
    assert ds.produced_count > 0


def test_generate_tasks_sorted_by_id():
    w = build_tiny_workspace()
    ds = GoldTaskGenerator().generate(w, requested_count=50, seed=42)
    ids = [t.task_id for t in ds.tasks]
    assert ids == sorted(ids)


def test_generate_deterministic():
    w = build_tiny_workspace()
    a = GoldTaskGenerator().generate(w, 50, 42)
    b = GoldTaskGenerator().generate(w, 50, 42)
    assert [t.task_id for t in a.tasks] == [t.task_id for t in b.tasks]
    assert [t.required_documents for t in a.tasks] == [t.required_documents for t in b.tasks]


def test_generate_empty_workspace_produces_zero():
    ds = GoldTaskGenerator().generate(build_empty_workspace(), 50, 42)
    assert ds.produced_count == 0
    assert ds.tasks == []


def test_generate_respects_requested_count_cap():
    w = build_tiny_workspace()
    ds = GoldTaskGenerator().generate(w, requested_count=3, seed=42)
    assert ds.produced_count <= 3


def test_rank_and_cap_quota_distributes_across_all_four_families():
    tasks: list[RetrievalTask] = []
    lobs = [EO_SLUG, "general_liability", "cyber_liability", "management_liability"]
    for family in TASK_FAMILIES:
        for i in range(50):
            tasks.append(
                RetrievalTask(
                    task_id=f"{family}_{i:03d}",
                    task_family=family,
                    line_of_business=lobs[i % len(lobs)],
                    client_id=f"client_{i}",
                    account_id=f"account_{i}",
                    target_year=2026,
                    user_query=f"query for {family} {i}",
                    required_documents=[f"doc_{family}_{i}"],
                )
            )
    result = GoldTaskGenerator._rank_and_cap(tasks, 50)
    counts = Counter(t.task_family for t in result)
    assert len(result) == 50
    for family in TASK_FAMILIES:
        assert 10 <= counts[family] <= 14, f"family {family} got {counts[family]} tasks"
